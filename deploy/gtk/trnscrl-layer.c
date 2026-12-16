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
 * Deployment: standalone binary, no GTK, no CTranslate2.
 */

#define _GNU_SOURCE
#include <cairo/cairo.h>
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

static struct {
    struct wl_display           *display;
    struct wl_compositor        *compositor;
    struct zwlr_layer_shell_v1  *layer_shell;
    struct wl_output            *output;
    struct wl_shm               *shm;
    struct wl_surface           *surface;
    struct zwlr_layer_surface_v1 *layer_surface;
    struct wl_buffer            *buffer;
    struct wl_shm_pool          *pool;
    void                        *shm_data;
    int                          shm_fd;
    cairo_surface_t             *cairo_surface;
    cairo_t                     *cairo;
    int                          state;
    int                          width;
    int                          height;
    bool                         configured;
    char                        *label;
    double                       pulse;
} st = {0};

/* ── Frame callback (removed — causes commit loops on Hyprland) ─
 *
 * The frame_done callback fires immediately after the first commit
 * (Hyprland sends configure events synchronously). Inside frame_done
 * we commit again → another configure → infinite commit loop.
 * The main loop redraws on state change; no frame callback needed.
 */

/* ── Layer surface ──────────────────────────────────────────── */

static void
layer_configure(void *d, struct zwlr_layer_surface_v1 *ls,
                uint32_t serial, uint32_t w, uint32_t h)
{
    (void)d; (void)ls;
    st.width = w; st.height = h; st.configured = true;
    zwlr_layer_surface_v1_ack_configure(ls, serial);
}

static void
layer_closed(void *d, struct zwlr_layer_surface_v1 *ls)
{
    (void)d; (void)ls;
    /* Will be recreated on next roundtrip if needed. */
}

static const struct zwlr_layer_surface_v1_listener layer_listener = {
    .configure = layer_configure,
    .closed    = layer_closed,
};

/* ── SHM buffer ─────────────────────────────────────────────── */

static int
create_shm_buffer(void)
{
    if (st.shm_fd >= 0) close(st.shm_fd);
    if (st.pool)         wl_shm_pool_destroy(st.pool);
    if (st.buffer)       wl_buffer_destroy(st.buffer);
    if (st.cairo_surface) cairo_surface_destroy(st.cairo_surface);
    if (st.cairo)         cairo_destroy(st.cairo);

    int stride = cairo_format_stride_for_width(CAIRO_FORMAT_ARGB32, PILL_W);
    int size   = stride * PILL_H;

    st.shm_fd = memfd_create("trnscrl", 0);
    if (st.shm_fd < 0) {
        st.shm_fd = open("/dev/zero", O_RDWR | O_CLOEXEC);
        if (st.shm_fd < 0) return -1;
    }
    ftruncate(st.shm_fd, size);
    st.shm_data = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
                       st.shm_fd, 0);

    st.pool  = wl_shm_create_pool(st.shm, st.shm_fd, size);
    st.buffer = wl_shm_pool_create_buffer(st.pool, 0,
                                          PILL_W, PILL_H, stride,
                                          WL_SHM_FORMAT_ARGB8888);
    st.cairo_surface = cairo_image_surface_create_for_data(
        st.shm_data, CAIRO_FORMAT_ARGB32, PILL_W, PILL_H, stride);
    st.cairo = cairo_create(st.cairo_surface);

    return 0;
}

/* ── Drawing ────────────────────────────────────────────────── */

static void
draw(void)
{
    if (!st.cairo) return;

    /* Background: fully transparent dark pill. */
    cairo_set_source_rgba(st.cairo, 0.0, 0.0, 0.0, 0.85);
    cairo_set_operator(st.cairo, CAIRO_OPERATOR_SOURCE);
    cairo_paint(st.cairo);

    /* Pill shape: rounded rect. */
    double cx = PILL_W / 2.0;
    double cy = PILL_H / 2.0;
    double rx = 18.0;
    double ry = 18.0;
    double bx = 10.0;
    double by = 5.0;
    double bw = PILL_W - 20.0;
    double bh = PILL_H - 10.0;

    cairo_move_to(st.cairo, bx, by + ry);
    cairo_line_to(st.cairo, bx, cy);
    cairo_arc(st.cairo, bx + rx, by + ry, rx, 1.0 * M_PI, 1.5 * M_PI);
    cairo_line_to(st.cairo, cx + bw/2.0, by);
    cairo_arc(st.cairo, bx + bw, by + ry, rx, 1.5 * M_PI, 2.0 * M_PI);
    cairo_line_to(st.cairo, cx + bw/2.0, by + bh);
    cairo_arc(st.cairo, bx + bw, cy + bh - ry, rx, 0.0, 0.5 * M_PI);
    cairo_line_to(st.cairo, bx, cy + bh);
    cairo_arc(st.cairo, bx + rx, cy + bh - ry, rx, 0.5 * M_PI, 1.0 * M_PI);
    cairo_close_path(st.cairo);
    cairo_fill(st.cairo);

    if (st.state == ST_DICTATING) {
        /* Pulsing dot (left) */
        double dot = 0.3 + 0.7 * (0.5 + 0.5 * cos(st.pulse));
        cairo_set_source_rgba(st.cairo, 0.85, 0.12, 0.12, dot);
        cairo_arc(st.cairo, 28, cy, 5.0, 0, 2 * M_PI);
        cairo_fill(st.cairo);

        /* Label text */
        cairo_set_source_rgba(st.cairo, 1.0, 1.0, 1.0, 0.9);
        cairo_select_font_face(st.cairo, "Inter, sans-serif",
                               CAIRO_FONT_SLANT_NORMAL,
                               CAIRO_FONT_WEIGHT_NORMAL);
        cairo_set_font_size(st.cairo, 14.0);
        cairo_move_to(st.cairo, 42, cy + 5);
        const char *txt = st.label ? st.label : "recording…";
        cairo_show_text(st.cairo, txt);
    } else {
        /* Small dot (left, dim) */
        cairo_set_source_rgba(st.cairo, 0.4, 0.4, 0.4, 0.5);
        cairo_arc(st.cairo, 28, cy, 4.0, 0, 2 * M_PI);
        cairo_fill(st.cairo);

        /* Brand text */
        cairo_set_source_rgba(st.cairo, 0.6, 0.6, 0.6, 0.7);
        cairo_select_font_face(st.cairo, "Inter, sans-serif",
                               CAIRO_FONT_SLANT_NORMAL,
                               CAIRO_FONT_WEIGHT_NORMAL);
        cairo_set_font_size(st.cairo, 13.0);
        cairo_move_to(st.cairo, 42, cy + 4);
        cairo_show_text(st.cairo, "trnscrb");
    }
}

/* ── Registry ───────────────────────────────────────────────── */

static void
registry_global(void *d, struct wl_registry *reg,
                uint32_t id, const char *iface, uint32_t ver)
{
    (void)ver;
    if      (strcmp(iface, wl_compositor_interface.name)   == 0 && !st.compositor)
        st.compositor = wl_registry_bind(reg, id, &wl_compositor_interface, 4);
    else if (strcmp(iface, zwlr_layer_shell_v1_interface.name) == 0 && !st.layer_shell)
        st.layer_shell = wl_registry_bind(reg, id, &zwlr_layer_shell_v1_interface, 4);
    else if (strcmp(iface, wl_output_interface.name)       == 0 && !st.output)
        st.output = wl_registry_bind(reg, id, &wl_output_interface, 3);
    else if (strcmp(iface, wl_shm_interface.name)          == 0 && !st.shm) {
        st.shm = wl_registry_bind(reg, id, &wl_shm_interface, 1);
        create_shm_buffer();
    }
}

static const struct wl_registry_listener reg_listener = {
    .global        = registry_global,
    .global_remove = NULL,
};

/* ── Main ───────────────────────────────────────────────────── */

int
main(int argc, char *argv[])
{
    st.display = wl_display_connect(NULL);
    if (!st.display) {
        fprintf(stderr, "trnscrl-layer: cannot connect to Wayland\n");
        return 1;
    }

    struct wl_registry *reg = wl_display_get_registry(st.display);
    wl_registry_add_listener(reg, &reg_listener, NULL);
    wl_display_roundtrip(st.display);

    if (!st.compositor || !st.layer_shell || !st.output || !st.shm) {
        fprintf(stderr, "trnscrl-layer: missing required globals\n");
        return 1;
    }

    /* Create surface and layer surface. */
    st.surface = wl_compositor_create_surface(st.compositor);

    st.layer_surface = zwlr_layer_shell_v1_get_layer_surface(
        st.layer_shell, st.surface, st.output,
        ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY, "trnscrl");
    zwlr_layer_surface_v1_add_listener(st.layer_surface, &layer_listener, NULL);

    zwlr_layer_surface_v1_set_anchor(st.layer_surface,
        ZWLR_LAYER_SURFACE_V1_ANCHOR_RIGHT |
        ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM);
    zwlr_layer_surface_v1_set_exclusive_zone(st.layer_surface, PILL_H);
    zwlr_layer_surface_v1_set_margin(st.layer_surface, 0, 0, 20, 0);
    zwlr_layer_surface_v1_set_size(st.layer_surface, PILL_W, PILL_H);

    /* Flush all binding + setup requests, then wait for the configure. */
    wl_display_flush(st.display);

    while (!st.configured) {
        while (wl_display_prepare_read(st.display) != 0)
            wl_display_dispatch_pending(st.display);
        wl_display_read_events(st.display);
        wl_display_dispatch_pending(st.display);
    }

    /* Commit once — compositor will handle the rest. */
    draw();
    wl_surface_commit(st.surface);

    fprintf(stderr, "trnscrl-layer: HUD layer ready\n");
    fflush(stderr);

    /* Main loop: poll on Wayland fd + stdin pipe, commit only on state change. */
    st.pulse = 0;
    int stdin_fd = STDIN_FILENO;
    
    /* Parse optional --stdin-fd N argument. */
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--stdin-fd=", 11) == 0) {
            stdin_fd = atoi(argv[i] + 11);
            break;
        }
    }
    
    /* Set stdin pipe to non-blocking so we don't block on read. */
    int flags = fcntl(stdin_fd, F_GETFL);
    fprintf(stderr, "trnscrl-layer: stdin_fd=%d flags=%d nonblock=%d\n", stdin_fd, flags, flags & O_NONBLOCK);
    fflush(stderr);
    fcntl(stdin_fd, F_SETFL, O_NONBLOCK);
    
    int wayland_fd = wl_display_get_fd(st.display);
    fprintf(stderr, "trnscrl-layer: wayland_fd=%d\n", wayland_fd);
    fflush(stderr);
    
    while (1) {
        struct pollfd pfd[2] = {
            { .fd = stdin_fd,    .events = POLLIN },
            { .fd = wayland_fd,  .events = POLLIN },
        };
        int n = poll(pfd, 2, -1);
        fprintf(stderr, "trnscrl-layer: poll n=%d stdin_revents=0x%x way_revents=0x%x\n", n, pfd[0].revents, pfd[1].revents);
        fflush(stderr);
        if (n <= 0) break;

        /* Process stdin data (non-blocking read). */
        if (pfd[0].revents & (POLLIN | POLLHUP)) {
            char line[256];
            ssize_t r = read(stdin_fd, line, sizeof(line) - 1);
            fprintf(stderr, "trnscrl-layer: read returned %zd\n", r);
            fflush(stderr);
            if (r <= 0) goto done;
            line[r > 0 ? r : 0] = '\0';
            
            /* Strip newline. */
            char *nl = strchr(line, '\n');
            if (nl) *nl = '\0';
            
            int s;
            if (sscanf(line, "state %d", &s) >= 1) {
                if (s != st.state) {
                    st.state = s;
                    st.pulse = 0;
                    draw();
                    wl_surface_commit(st.surface);
                    while (wl_display_prepare_read(st.display) != 0)
                        wl_display_dispatch_pending(st.display);
                    wl_display_read_events(st.display);
                    wl_display_dispatch_pending(st.display);
                }
                /* Extract optional label. */
                char *sep = strstr(line, " ");
                if (sep) {
                    free(st.label);
                    st.label = strdup(sep + 1);
                }
            }
        }
        
        /* Process Wayland events. */
        if (pfd[1].revents & (POLLIN | POLLHUP)) {
            fprintf(stderr, "trnscrl-layer: processing wayland events\n");
            fflush(stderr);
            while (wl_display_prepare_read(st.display) != 0)
                wl_display_dispatch_pending(st.display);
            wl_display_read_events(st.display);
            wl_display_dispatch_pending(st.display);
        }
    }

done:
cleanup:

    /* Cleanup. */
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
    return 0;
}