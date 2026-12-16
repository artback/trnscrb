/* trnscrl-layer.c — pure libwayland + SHM HUD layer surface.
 *
 * Hyprland 0.57 freezes the frame clock on layer surfaces that use
 * scaled dmabuf buffers. GTK 4.24 always uses dmabuf at scale=2.
 * This program uses wl_shm at scale=1 — the same approach waybar
 * uses, which works reliably on Hyprland 0.57+.
 *
 * Protocol (stdin, line-delimited):
 *   state <0|1> [label]
 *     0 = idle, 1 = dictating. Optional label for recording text.
 *
 * This module is compiled standalone AND as part of the shell.
 * When standalone, it uses fork+pipe+dup2 for stdin setup.
 * When compiled as part of the shell (GTK layer mode), it uses
 * the shell's GLib main loop for polling Wayland + pipe.
 */

#define _GNU_SOURCE
#include <cairo/cairo.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <wayland-client.h>
#include <wayland-client-protocol.h>
#include <wlr-layer-shell-unstable-v1-client-protocol.h>

/* Logical (unscaled) dimensions. Scale=1 always. */
static const int PILL_W   = 156;
static const int PILL_H   = 40;

/* State. */
enum { ST_IDLE, ST_DICTATING };

/* Original stdin (pipe read end) saved before any fd allocation. */
static int saved_stdin = -1;

/* --- State struct --------------------------------------------------------- */

static struct {
    struct wl_display           *display;
    struct wl_compositor        *compositor;
    struct zwlr_layer_shell_v1  *layer_shell;
    struct wl_output            *output;
    struct wl_shm               *shm;
    struct wl_surface           *surface;
    struct zwlr_layer_surface_v1 *layer_surface;
    struct wl_shm_pool          *pool;
    struct wl_buffer            *buffer;
    cairo_t                     *cairo;
    cairo_surface_t             *cairo_surface;
    int                          shm_fd;
    char                        *label;
    int                          state;
    int                          pulse;
    int                          width;
    int                          height;
} st;

/* --- wl_shm --------------------------------------------------------------- */

static void shm_format_handler(void *data, struct wl_shm *shm,
                                uint32_t format) { }
static const struct wl_shm_listener shm_listener = { shm_format_handler };

/* --- wl_output ------------------------------------------------------------ */

static void output_geometry_handler(void *data, struct wl_output *output,
                                     int32_t x, int32_t y,
                                     int32_t phys_width, int32_t phys_height,
                                     int32_t subpixel, const char *make,
                                     const char *model, int32_t transform) { }
static void output_mode_handler(void *data, struct wl_output *output,
                                 uint32_t flags, int32_t width,
                                 int32_t height, int32_t refresh) { }
static void output_done_handler(void *data, struct wl_output *output) { }
static void output_scale_handler(void *data, struct wl_output *output,
                                  int32_t scale) { }
static void output_name_handler(void *data, struct wl_output *output,
                                 const char *name) { }
static void output_description_handler(void *data, struct wl_output *output,
                                        const char *desc) { }
static const struct wl_output_listener output_listener = {
    .geometry    = output_geometry_handler,
    .mode        = output_mode_handler,
    .done        = output_done_handler,
    .scale       = output_scale_handler,
    .name        = output_name_handler,
    .description = output_description_handler,
};

/* --- wl_registry ---------------------------------------------------------- */

static void registry_global_handler(void *data, struct wl_registry *reg,
                                      uint32_t id, const char *iface,
                                      uint32_t version) {
    if (strcmp(iface, "wl_compositor") == 0 && !st.compositor)
        st.compositor = wl_registry_bind(reg, id, &wl_compositor_interface, 4);
    else if (strcmp(iface, "zwlr_layer_shell_v1") == 0 && !st.layer_shell)
        st.layer_shell = wl_registry_bind(reg, id, &zwlr_layer_shell_v1_interface, 1);
    else if (strcmp(iface, "wl_shm") == 0 && !st.shm)
        st.shm = wl_registry_bind(reg, id, &wl_shm_interface, 1);
    else if (strcmp(iface, "wl_output") == 0 && !st.output) {
        st.output = wl_registry_bind(reg, id, &wl_output_interface, 4);
        wl_output_add_listener(st.output, &output_listener, NULL);
    }
}
static void registry_global_remove_handler(void *data, struct wl_registry *reg,
                                             uint32_t name) { }
static const struct wl_registry_listener registry_listener = {
    .global        = registry_global_handler,
    .global_remove = registry_global_remove_handler,
};

/* --- frame callback (for initial sync) ------------------------------------ */

static void frame_done_handler(void *data, struct wl_callback *cb, uint32_t time) {
    wl_callback_destroy(cb);
}
static const struct wl_callback_listener frame_listener = {
    .done = frame_done_handler,
};

/* --- layer surface -------------------------------------------------------- */

static void layer_configure_handler(void *data,
                                     struct zwlr_layer_surface_v1 *surface,
                                     uint32_t serial, uint32_t w, uint32_t h) {
    st.width  = w;
    st.height = h;
    zwlr_layer_surface_v1_ack_configure(surface, serial);
}
static void layer_closed_handler(void *data,
                                  struct zwlr_layer_surface_v1 *surface) {
    zwlr_layer_surface_v1_destroy(surface);
    st.surface = NULL;
}
static const struct zwlr_layer_surface_v1_listener layer_listener = {
    .configure = layer_configure_handler,
    .closed    = layer_closed_handler,
};

/* --- drawing -------------------------------------------------------------- */

static int *alloc_shm_buffer(size_t size, int *fd_out) {
    int fd = memfd_create("trnscrl", 0);
    if (fd < 0) {
        perror("trnscrl-layer: memfd_create");
        return NULL;
    }
    if (ftruncate(fd, size) < 0) {
        perror("trnscrl-layer: ftruncate");
        close(fd);
        return NULL;
    }
    *fd_out = fd;
    return mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
}

static void draw(void) {
    size_t stride = cairo_format_stride_for_width(CAIRO_FORMAT_ARGB32, st.width);
    size_t size   = stride * st.height;

    if (st.buffer)      wl_buffer_destroy(st.buffer);
    if (st.pool)        wl_shm_pool_destroy(st.pool);
    if (st.shm_fd >= 0) close(st.shm_fd);
    if (st.cairo_surface) cairo_surface_destroy(st.cairo_surface);
    if (st.cairo)         cairo_destroy(st.cairo);

    int *ptr = alloc_shm_buffer(size, &st.shm_fd);
    if (!ptr) return;

    st.pool = wl_shm_create_pool(st.shm, st.shm_fd, size);
    st.buffer = wl_shm_pool_create_buffer(st.pool, 0, st.width, st.height,
                                           stride, WL_SHM_FORMAT_ARGB8888);
    wl_shm_pool_destroy(st.pool);
    st.pool = NULL;

    st.cairo_surface = cairo_image_surface_create_for_data(
            (unsigned char *)ptr, CAIRO_FORMAT_ARGB32, st.width, st.height, stride);
    st.cairo = cairo_create(st.cairo_surface);

    /* Clear. */
    cairo_set_source_rgba(st.cairo, 0, 0, 0, 0);
    cairo_paint(st.cairo);

    /* Pill background. */
    double margin = 2.0;
    double pill_l = margin;
    double pill_t = (st.height - PILL_H) / 2.0;
    double pill_r = st.width - margin;
    double pill_b = pill_t + PILL_H;

    cairo_set_source_rgba(st.cairo, 0.12, 0.12, 0.12, 1.0);
    cairo_move_to(st.cairo, pill_l + 12.0, pill_t);
    cairo_line_to(st.cairo, pill_r - 12.0, pill_t);
    cairo_arc(st.cairo, pill_r - 12.0, pill_t + 12.0, 12.0, -M_PI_2, 0);
    cairo_line_to(st.cairo, pill_r, pill_b - 12.0);
    cairo_arc(st.cairo, pill_r - 12.0, pill_b - 12.0, 12.0, 0, M_PI_2);
    cairo_line_to(st.cairo, pill_l + 12.0, pill_b);
    cairo_arc(st.cairo, pill_l + 12.0, pill_b - 12.0, 12.0, M_PI_2, M_PI);
    cairo_line_to(st.cairo, pill_l, pill_t + 12.0);
    cairo_arc(st.cairo, pill_l + 12.0, pill_t + 12.0, 12.0, M_PI, M_PI_2);
    cairo_close_path(st.cairo);
    cairo_fill(st.cairo);

    /* Dot indicator. */
    double dot_x = pill_l + 24.0;
    double dot_y = pill_t + PILL_H / 2.0;
    cairo_set_source_rgba(st.cairo, 0.9, 0.15, 0.15, 1.0);
    cairo_arc(st.cairo, dot_x, dot_y, 4.0, 0, M_PI * 2);
    cairo_fill(st.cairo);

    /* Label. */
    cairo_set_source_rgba(st.cairo, 1.0, 1.0, 1.0, 1.0);
    cairo_select_font_face(st.cairo, "Inter, sans-serif",
                           CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_NORMAL);
    cairo_set_font_size(st.cairo, 14.0);
    double label_y = pill_t + PILL_H / 2.0 + 5.0;
    double label_x = pill_l + 40.0;
    const char *text;
    if (st.state == ST_DICTATING) {
        if (st.label && st.label[0])
            text = st.label;
        else
            text = "listening";
    } else {
        text = "idle";
    }
    cairo_show_text(st.cairo, text);

    /* Commit surface. */
    wl_surface_attach(st.surface, st.buffer, 0, 0);
    wl_surface_damage_buffer(st.surface, 0, 0, INT32_MAX, INT32_MAX);
}

/* --- Wayland init (shared between standalone and in-process modes) ---------- */

/* Initialize the HUD layer surface. Returns 0 on success. */
int
trnscrl_init(void) {
    st.display = wl_display_connect(NULL);
    if (!st.display) {
        fprintf(stderr, "trnscrl-layer: cannot connect to Wayland display\n");
        return -1;
    }

    /* Save original stdin (pipe read end) — memfd_create may grab fd 0. */
    if (saved_stdin < 0)
        saved_stdin = dup(STDIN_FILENO);

    /* Sync to confirm connection. */
    struct wl_callback *cb = wl_display_sync(st.display);
    wl_callback_add_listener(cb, &frame_listener, NULL);
    wl_display_dispatch(st.display);
    wl_display_roundtrip(st.display);

    /* Bind globals. */
    struct wl_registry *reg = wl_display_get_registry(st.display);
    wl_registry_add_listener(reg, &registry_listener, NULL);
    wl_display_dispatch(st.display);
    wl_display_roundtrip(st.display);

    if (!st.compositor || !st.layer_shell || !st.shm || !st.output) {
        fprintf(stderr, "trnscrl-layer: missing required Wayland interface\n");
        return -1;
    }

    /* Create wl_shm pool (dummy, actual pool created in draw()). */
    wl_shm_add_listener(st.shm, &shm_listener, NULL);
    wl_display_roundtrip(st.display);

    /* Create surface and layer surface. */
    st.surface = wl_compositor_create_surface(st.compositor);
    st.layer_surface = zwlr_layer_shell_v1_get_layer_surface(st.layer_shell,
        st.surface, st.output, ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY, "trnscrl");
    zwlr_layer_surface_v1_add_listener(st.layer_surface, &layer_listener, NULL);
    zwlr_layer_surface_v1_set_size(st.layer_surface, PILL_W, PILL_H);
    zwlr_layer_surface_v1_set_anchor(st.layer_surface,
        ZWLR_LAYER_SURFACE_V1_ANCHOR_TOP | ZWLR_LAYER_SURFACE_V1_ANCHOR_LEFT | ZWLR_LAYER_SURFACE_V1_ANCHOR_RIGHT);
    zwlr_layer_surface_v1_set_exclusive_zone(st.layer_surface, 0);
    zwlr_layer_surface_v1_set_margin(st.layer_surface, 0, 0, 0, 0);
    wl_surface_commit(st.surface);

    /* Wait for initial configure. */
    wl_display_roundtrip(st.display);
    if (st.width == 0 || st.height == 0) {
        fprintf(stderr, "trnscrl-layer: no layer surface size\n");
        return -1;
    }

    /* Initial draw — memfd_create may have overwritten fd 0 (stdin). */
    draw();
    wl_surface_commit(st.surface);
    if (saved_stdin >= 0) {
        dup2(saved_stdin, STDIN_FILENO);
        close(saved_stdin);
        saved_stdin = -1;
    }

    /* Reset state. */
    st.state  = ST_IDLE;
    st.label  = NULL;
    st.pulse  = 0;

    return 0;
}

/* Commit a state change. Call this from the main loop when state changes. */
void
trnscrl_commit(void) {
    draw();
    wl_surface_commit(st.surface);
}

/* Update label from incoming message. */
void
trnscrl_update_label(const char *text) {
    free(st.label);
    st.label = strdup(text);
}

/* Process a state message. Returns 0 if state changed, -1 if not. */
int
trnscrl_process_state(int s, const char *label) {
    if (s != st.state) {
        st.state = s;
        st.pulse = 0;
        if (label && label[0]) {
            trnscrl_update_label(label);
        }
        return 1; /* state changed — caller should call trnscrl_commit() */
    }
    if (label && label[0]) {
        trnscrl_update_label(label);
    }
    return 0; /* state unchanged */
}

/* Cleanup. */
void
trnscrl_cleanup(void) {
    if (st.cairo)         cairo_destroy(st.cairo);
    if (st.cairo_surface) cairo_surface_destroy(st.cairo_surface);
    if (st.buffer)        wl_buffer_destroy(st.buffer);
    if (st.pool)          wl_shm_pool_destroy(st.pool);
    if (st.shm_fd >= 0)   close(st.shm_fd);
    if (st.layer_surface) zwlr_layer_surface_v1_destroy(st.layer_surface);
    if (st.surface)       wl_surface_destroy(st.surface);
    if (st.output)        wl_output_destroy(st.output);
    if (st.shm)           wl_shm_destroy(st.shm);
    if (st.layer_shell)   zwlr_layer_shell_v1_destroy(st.layer_shell);
    if (st.compositor)    wl_compositor_destroy(st.compositor);
    wl_display_disconnect(st.display);
}

/* --- Standalone main ------------------------------------------------------ */

int
main(int argc, char *argv[]) {
    fprintf(stderr, "trnscrl-layer: starting\n");

    if (trnscrl_init() < 0) return 1;

    fprintf(stderr, "trnscrl-layer: HUD layer ready\n");
    fflush(stderr);

    /* Set stdin to non-blocking. */
    fcntl(STDIN_FILENO, F_SETFL, O_NONBLOCK);

    int wayland_fd = wl_display_get_fd(st.display);
    fprintf(stderr, "trnscrl-layer: main loop, wl_fd=%d\n", wayland_fd);
    fflush(stderr);

    while (1) {
        dprintf(2, "trnscrl-layer: poll\n");
        struct pollfd pfd[2] = {
            { .fd = STDIN_FILENO, .events = POLLIN },
            { .fd = wayland_fd,   .events = POLLIN },
        };
        int n = poll(pfd, 2, -1);
        dprintf(2, "trnscrl-layer: poll n=%d sock=%d wl=%d\n", n, pfd[0].revents, pfd[1].revents);
        if (n <= 0) break;

        /* Process stdin data (non-blocking read). */
        if (pfd[0].revents & (POLLIN | POLLHUP)) {
            char line[256] = {0};
            ssize_t r = read(STDIN_FILENO, line, sizeof(line) - 1);
            int dump_len = (r > 0 && r < 80) ? (int)r : (r > 0 ? 80 : 0);
            dprintf(2, "trnscrl-layer: read r=%zd errno=%d len=%d data=\"", r, errno, dump_len);
            dprintf(2, "%.*s", dump_len, line);
            dprintf(2, "\"\n");
            if (r <= 0) {
                /* Pipe closed/error — just continue polling. */
                continue;
            }
            line[r > 0 ? r : 0] = '\0';

            /* Process line-delimited messages. */
            char *tok = line;
            while (*tok) {
                char *nl = strchr(tok, '\n');
                if (nl) *nl = '\0';
                int s = ST_IDLE;
                char *label = NULL;
                if (strncmp(tok, "state ", 6) == 0) {
                    char *p = tok + 6;
                    while (*p >= '0' && *p <= '9') p++;
                    if (*p == ' ') { p++; label = p; }
                    else if (*p == '\0') { label = NULL; }
                    /* Parse the number before digits. */
                    char *ns = tok + 6;
                    if (sscanf(ns, "%d", &s) < 1) s = ST_IDLE;
                }
                if (strncmp(tok, "state ", 6) == 0 && trnscrl_process_state(s, label)) {
                    draw();
                    wl_surface_commit(st.surface);
                }
                tok = nl ? nl + 1 : tok + strlen(tok);
            }
        }

        /* Process Wayland events. */
        if (pfd[1].revents & (POLLIN | POLLHUP)) {
            while (wl_display_prepare_read(st.display) != 0)
                wl_display_dispatch_pending(st.display);
            wl_display_read_events(st.display);
            wl_display_dispatch_pending(st.display);
        }
    }

    trnscrl_cleanup();
    return 0;
}