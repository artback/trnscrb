/*
 * trnscrb GTK shell — the Linux counterpart of the macOS menu-bar app.
 *
 * It is a thin renderer: the Swift daemon owns the session state machine, and
 * this window speaks newline-delimited JSON to its Unix socket. Colours,
 * geometry and strings come from ui-spec.json, the same contract the macOS
 * app renders (UISpec in TrnscrbCore), so the two shells cannot drift:
 * `trnscrb spec --check` fails CI when the committed file diverges, and this
 * shell reads it at runtime rather than hardcoding a second copy.
 *
 * The spec is looked up in this order:
 *   $XDG_CONFIG_HOME/trnscrb/ui-spec.json   (written by the daemon)
 *   $HOME/.config/trnscrb/ui-spec.json
 *   /usr/local/share/trnscrb/ui-spec.json   (shipped in the container image)
 * Missing values fall back to the UISpec.default values compiled in below.
 *
 * build: cc trnscrb-shell.c -o trnscrb-shell $(pkg-config --cflags --libs gtk4)
 */
#define _GNU_SOURCE
#include <gtk/gtk.h>
#include <gio/gunixsocketaddress.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/time.h>

/* UISpec.default fallbacks — kept in sync by deploy/ui-parity.sh, which also
 * enforces that the committed ui-spec.json equals the Swift in-code default. */
#define FALLBACK_HUD_WIDTH 156.0
#define FALLBACK_HUD_HEIGHT 40.0
#define FALLBACK_HUD_RADIUS 20.0
#define FALLBACK_BORDER_WIDTH 1.0
#define FALLBACK_FONT_SIZE 12.0
#define FALLBACK_BOTTOM_INSET 120.0
#define FALLBACK_HUD_BG "#17171CF0"
#define FALLBACK_BORDER_COLOR "#FFFFFF17"
#define FALLBACK_LABEL_COLOR "#EBEBEB"
#define FALLBACK_DOT_COLOR "#FF3B30"
#define FALLBACK_S_LISTENING "Listening"
#define FALLBACK_S_IDLE "Idle"
#define FALLBACK_S_RECORDING "Recording"
#define FALLBACK_S_TRANSCRIBING "Transcribing"
#define FALLBACK_S_START "Start recording"
#define FALLBACK_S_STOP "Stop recording"
#define FALLBACK_S_DICTATION "Dictation"

typedef struct {
    GtkApplication *app;
    GtkWidget *hud;
    GtkWidget *hud_pill;
    GtkWidget *hud_dot;
    guint pulse_id;
    GtkWidget *hud_label;
    GSocketClient *client;
    GSocketConnection *connection;
    GDataInputStream *in;
    guint reconnect_id;
    char socket_path[512];
    char *state;
    /* trnscrl-layer subprocess (pure libwayland + SHM HUD pill). */
    int layer_pipe;        /* write end of pipe to child stdin */
    int layer_daemon_state; /* last daemon state sent to child (-1 = unset) */
    /* Spec values (fall back to the #defines when the file is absent). */
    gboolean hud_is_layer;
    double hud_width;
    double hud_height;
    double corner_radius;
    double border_width;
    double font_size;
    double bottom_inset;
    char *hud_bg;
    char *border_color;
    char *label_color;
    char *dot_color;
    char *s_listening;
    char *s_idle;
    char *s_recording;
    char *s_transcribing;
    char *s_start;
    char *s_stop;
    char *s_dictation;
} Shell;

/* Forward declarations — used by apply_state below. */
static void send_layer_state(Shell *shell, const char *daemon_state);
static void close_trnscrl_layer(Shell *shell);

/* Minimal JSON field extraction: the protocol is flat, so a full parser is
 * unnecessary. Returns a newly allocated string or NULL. */
static char *json_field(const char *json, const char *key) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *at = strstr(json, pattern);
    if (!at) return NULL;
    at = strchr(at + strlen(pattern), ':');
    if (!at) return NULL;
    at++;
    while (*at == ' ') at++;
    if (*at == '"') {
        at++;
        const char *end = strchr(at, '"');
        if (!end) return NULL;
        return g_strndup(at, (gsize)(end - at));
    }
    const char *end = at;
    while (*end && *end != ',' && *end != '}' && *end != '\n') end++;
    return g_strndup(at, (gsize)(end - at));
}

/* One level of nesting: locate the object whose key is `obj` (the HUD and
 * Strings objects contain only primitive values, so the first '}' closes
 * it) and extract `key` from inside it. */
static char *json_nested_field(const char *json, const char *obj, const char *key) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", obj);
    const char *at = strstr(json, pattern);
    if (!at) return NULL;
    at += strlen(pattern);
    const char *open = strchr(at, '{');
    if (!open) return NULL;
    const char *close = strchr(open, '}');
    if (!close) return NULL;
    char *slice = g_strndup(open + 1, (gsize)(close - open - 1));
    char *value = json_field(slice, key);
    g_free(slice);
    return value;
}

static char *read_file(const char *path) {
    char *contents = NULL;
    gsize length = 0;
    if (g_file_get_contents(path, &contents, &length, NULL)) return contents;
    return NULL;
}

static char *spec_str(const char *spec, const char *obj, const char *key,
                      const char *fallback) {
    if (spec) {
        char *value = json_nested_field(spec, obj, key);
        if (value) return value;
    }
    return g_strdup(fallback);
}

static double spec_double(const char *spec, const char *obj, const char *key,
                          double fallback) {
    if (!spec) return fallback;
    char *value = json_nested_field(spec, obj, key);
    if (!value) return fallback;
    double number = g_ascii_strtod(value, NULL);
    g_free(value);
    return number;
}

static void load_spec(Shell *shell) {
    const char *config_home_env = g_getenv("XDG_CONFIG_HOME");
    char *config_home = (config_home_env && config_home_env[0] != '\0')
        ? g_strdup(config_home_env)
        : g_build_filename(g_get_home_dir(), ".config", NULL);
    char *paths[2] = {
        g_build_filename(config_home, "trnscrb", "ui-spec.json", NULL),
        g_strdup("/usr/local/share/trnscrb/ui-spec.json"),
    };
    g_free(config_home);

    char *spec = NULL;
    for (int i = 0; i < 2 && !spec; i++) {
        spec = read_file(paths[i]);
        g_free(paths[i]);
    }

    shell->hud_width = spec_double(spec, "hud", "width", FALLBACK_HUD_WIDTH);
    shell->hud_height = spec_double(spec, "hud", "height", FALLBACK_HUD_HEIGHT);
    shell->corner_radius = spec_double(spec, "hud", "cornerRadius", FALLBACK_HUD_RADIUS);
    shell->border_width = spec_double(spec, "hud", "borderWidth", FALLBACK_BORDER_WIDTH);
    shell->font_size = spec_double(spec, "hud", "fontSize", FALLBACK_FONT_SIZE);
    shell->bottom_inset = spec_double(spec, "hud", "bottomInset", FALLBACK_BOTTOM_INSET);
    shell->hud_bg = spec_str(spec, "hud", "background", FALLBACK_HUD_BG);
    shell->border_color = spec_str(spec, "hud", "borderColor", FALLBACK_BORDER_COLOR);
    shell->label_color = spec_str(spec, "hud", "labelColor", FALLBACK_LABEL_COLOR);
    shell->dot_color = spec_str(spec, "hud", "dotColor", FALLBACK_DOT_COLOR);
    shell->s_listening = spec_str(spec, "strings", "listening", FALLBACK_S_LISTENING);
    shell->s_idle = spec_str(spec, "strings", "idle", FALLBACK_S_IDLE);
    shell->s_recording = spec_str(spec, "strings", "recording", FALLBACK_S_RECORDING);
    shell->s_transcribing = spec_str(spec, "strings", "transcribing", FALLBACK_S_TRANSCRIBING);
    shell->s_start = spec_str(spec, "strings", "startRecording", FALLBACK_S_START);
    shell->s_stop = spec_str(spec, "strings", "stopRecording", FALLBACK_S_STOP);
    shell->s_dictation = spec_str(spec, "strings", "dictation", FALLBACK_S_DICTATION);
    g_free(spec);
}

static void send_command(Shell *shell, const char *json) {
    if (!shell->connection) return;
    GOutputStream *out = g_io_stream_get_output_stream(G_IO_STREAM(shell->connection));
    gsize written = 0;
    char *line = g_strdup_printf("%s\n", json);
    g_output_stream_write_all(out, line, strlen(line), &written, NULL, NULL);
    g_free(line);
}

/* Fallback for non-layer HUDs (X11, or a Wayland compositor without the
 * layer-shell protocol): park the pill bottom-centre of the primary monitor
 * like the macOS app. Some distro GTK builds (the Ubuntu noble container's
 * 4.14.5, for example) omit the monitor-enumeration and window-positioning
 * symbols, while others (Arch's 4.24) have them. Probe at runtime: when
 * present, position; when absent, let the compositor place the window.
 * dlsym keeps the references out of the link line, so the same binary
 * compiles against either GTK. */
typedef void (*hud_move_fn)(GtkWidget *, int, int);
typedef void *(*hud_primary_fn)(gpointer);
typedef void (*hud_unref_fn)(gpointer);
typedef void (*hud_geom_fn)(gpointer, int *, int *, int *, int *);

static void position_hud(Shell *shell) {
    hud_move_fn move = (hud_move_fn)dlsym(RTLD_DEFAULT, "gtk_window_move");
    hud_primary_fn primary = (hud_primary_fn)dlsym(RTLD_DEFAULT, "gdk_display_get_primary_monitor");
    hud_unref_fn unref = (hud_unref_fn)dlsym(RTLD_DEFAULT, "gdk_monitor_unref");
    hud_geom_fn geometry = (hud_geom_fn)dlsym(RTLD_DEFAULT, "gdk_monitor_get_geometry");
    if (!move || !primary || !unref || !geometry) return;

    GdkDisplay *display = gdk_display_get_default();
    if (!display) return;
    GdkMonitor *monitor = primary(display);
    if (!monitor) return;
    int x = 0, y = 0, w = 0, h = 0;
    geometry(monitor, &x, &y, &w, &h);
    unref(monitor);
    move(shell->hud, x + (w - (int)shell->hud_width) / 2,
               y + h - (int)shell->hud_height - (int)shell->bottom_inset);
}

/* Layer Shell (Wayland only). The HUD becomes a TOP-layer surface anchored
 * to the bottom edge: the compositor centres it horizontally, and a
 * transparent strip at the surface's bottom carries the bottomInset — the
 * same geometry the macOS pill draws, with no per-compositor config.
 *
 * The layer surface is created by liblayer-shell-preload.so, shipped by the
 * gtk4-layer-shell package alongside the main library: it is LD_PRELOADed
 * into the process and turns the app's Wayland surface into a layer surface
 * via LAYER_* environment variables. The main library's own API is unusable
 * from a dlopen: its libwayland shim only intercepts requests when its
 * symbols resolve ahead of libwayland-client's, and preloading the main
 * library broke request marshalling on Hyprland. A binary cannot preload
 * itself, so when the library is present the shell re-execs once with the
 * environment set; the guard variable keeps it a single step. The HUD
 * window stays mapped at all times (the pill content is toggled) so the
 * layer surface is created once at startup and never destroyed.
 *
 * When the library is absent (or on X11) the HUD is a plain window:
 * position_hud handles X11, and on Wayland a compositor rule (class +
 * title "trnscrb-hud") floats it and pins it bottom-centre. */
static char *g_argv0 = "trnscrb-shell";

/* GDK4 has no gdk_display_is_wayland — the backend is identified by the
 * display name ("wayland-1", "wayland-N"). */
static gboolean display_is_wayland(void) {
    GdkDisplay *display = gdk_display_get_default();
    if (!display) return FALSE;
    const char *name = gdk_display_get_name(display);
    return name && g_str_has_prefix(name, "wayland");
}

static gboolean layer_preload_active(void) {
    return g_getenv("TRNSCRB_LAYER_PRELOAD") != NULL;
}

static char *preload_append(char **list, const char *path) {
    char *next = g_strdup_printf("%s%s%s", *list, **list ? ":" : "", path);
    g_free(*list);
    *list = next;
    return next;
}

static void relaunch_with_layer_preload(Shell *shell) {
    if (layer_preload_active() || !display_is_wayland())
        return;
    const char *candidates[] = {
        "/usr/lib/liblayer-shell-preload.so",
        "/usr/local/lib/liblayer-shell-preload.so",
    };
    /* The viewport blocker must precede the layer shim in search order:
     * both hook wl_proxy_marshal_array_flags, and the shim resolves the
     * real function straight from libwayland, bypassing anything after
     * itself. (Hyprland 0.57 freezes layer surfaces that scale via
     * wp_viewport — quickshell#1130; the blocker makes GDK use
     * wl_surface.set_buffer_scale instead.) */
    const char *blockers[] = {
        "/usr/local/lib/trnscrb-no-viewport.so",
        "/usr/lib/trnscrb-no-viewport.so",
    };
    for (gsize i = 0; i < G_N_ELEMENTS(candidates); i++) {
        if (!g_file_test(candidates[i], G_FILE_TEST_IS_REGULAR))
            continue;
        const char *existing = g_getenv("LD_PRELOAD");
        char *preload = g_strdup(existing && *existing ? existing : "");
        for (gsize b = 0; b < G_N_ELEMENTS(blockers); b++) {
            if (g_file_test(blockers[b], G_FILE_TEST_IS_REGULAR) &&
                !g_strstr_len(preload, -1, blockers[b]))
                preload_append(&preload, blockers[b]);
        }
        preload_append(&preload, candidates[i]);
        fprintf(stderr,
                "trnscrb-shell: relaunching with LD_PRELOAD=%s (layer-shell preloads)\n",
                preload);
        g_setenv("LD_PRELOAD", preload, TRUE);
        g_setenv("TRNSCRB_LAYER_PRELOAD", "1", TRUE);
        g_setenv("LAYER_LAYER", "t", TRUE);
        /* Default anchor is bottom; an operator-set LAYER_ANCHOR (including empty
         * = no anchors) wins. Hyprland 0.57 never re-presents anchored
         * layer surfaces after the first frame, so empty is the test path. */
        if (!g_getenv("LAYER_ANCHOR"))
            g_setenv("LAYER_ANCHOR", "b", TRUE);
        g_setenv("LAYER_KEYBOARD", "n", TRUE);
        g_setenv("LAYER_NAMESPACE", "trnscrb-hud", TRUE);
        char width[16], height[16];
        snprintf(width, sizeof(width), "%.0f", shell->hud_width);
        /* The pill sits at the top of the surface; the transparent bottom
         * carries the bottomInset. */
        snprintf(height, sizeof(height), "%.0f",
                 shell->hud_height + shell->bottom_inset);
        g_setenv("LAYER_WIDTH", width, TRUE);
        g_setenv("LAYER_HEIGHT", height, TRUE);
        g_free(preload);
        execl("/proc/self/exe", g_argv0, (char *)NULL);
        fprintf(stderr, "trnscrb-shell: relaunch failed: %s\n", strerror(errno));
        return; /* one attempt, then the plain-window fallback stands */
    }
}

/* The recording dot pulses while dictating — the same rhythm as the
 * macOS HUD (opacity 0.3 -> 1.0 over 0.8 s, autoreversed). GTK4 CSS has
 * no keyframe animations, so the shell drives the opacity from a timer.
 * The table is one cosine period precomputed (16 steps × 100 ms = 1.6 s)
 * so no math library is needed at link time. */
static const gdouble PULSE_OPACITY[16] = {
    0.30, 0.33, 0.40, 0.52, 0.65, 0.78, 0.90, 0.97,
    1.00, 0.97, 0.90, 0.78, 0.65, 0.52, 0.40, 0.33,
};

static gboolean pulse_tick(gpointer user_data) {
    Shell *shell = user_data;
    static guint step = 0;
    gtk_widget_set_opacity(shell->hud_dot, PULSE_OPACITY[step]);
    step = (step + 1) % 16;
    return G_SOURCE_CONTINUE;
}

static void apply_state(Shell *shell, const char *state) {
    g_free(shell->state);
    shell->state = g_strdup(state ? state : "idle");

    /* HUD pill updates only (the main window no longer exists). The window
     * itself stays mapped at all times — in layer mode the surface must
     * persist, so only the pill content is toggled. */
    gboolean dictating = strcmp(shell->state, "dictating") == 0;
    fprintf(stderr, "trnscrb-shell: state -> %s (layer=%d)\n",
            shell->state, shell->hud_is_layer);
    /* The pill hides via opacity, not visibility: hiding a widget produces
     * no new frame commit, and the layer compositor keeps displaying the
     * last committed buffer, so a visibility toggle leaves the pill stuck
     * on screen. An opacity change always redraws and commits a fresh
     * (transparent) frame. (Must not be set before the window is presented:
     * opacity 0.0 on an unrealized widget kills the layer surface.) */
    gtk_widget_set_opacity(shell->hud_pill, dictating ? 1.0 : 0.0);
    if (dictating && !shell->hud_is_layer)
        gtk_window_present(GTK_WINDOW(shell->hud));
    if (dictating && shell->pulse_id == 0)
        shell->pulse_id = g_timeout_add(100, pulse_tick, shell);
    else if (!dictating && shell->pulse_id != 0) {
        g_source_remove(shell->pulse_id);
        shell->pulse_id = 0;
        if (shell->hud_dot)
            gtk_widget_set_opacity(shell->hud_dot, 1.0);
    }
    if (shell->hud_label) {
        const char *human = shell->s_idle;
        if (strcmp(shell->state, "recording") == 0) human = shell->s_recording;
        else if (strcmp(shell->state, "dictating") == 0) human = shell->s_listening;
        else if (strcmp(shell->state, "transcribing") == 0) human = shell->s_transcribing;
        gtk_label_set_text(GTK_LABEL(shell->hud_label), human);
    }
    if (dictating && !shell->hud_is_layer)
        position_hud(shell);

    /* Send state update to trnscrl-layer subprocess (if active). */
    send_layer_state(shell, state);
}

/* trnscrl-layer subprocess — pure libwayland + SHM HUD pill.
 * Hyprland 0.57 freezes the frame clock on scaled dmabuf layer surfaces.
 * GTK 4.24 always uses dmabuf at scale=2 on HiDPI.
 * trnscrl-layer uses wl_shm at scale=1 — the same approach waybar uses.
 *
 * IPC: pipe. Parent fork+execs child, child dup2s pipe read end to stdin.
 * Shell writes "state <0|1> [label]\n" to pipe write end. */

static int
spawn_trnscrl_layer(Shell *shell) {
    if (shell->layer_pipe > 0) return 0;

    const char *layer_bin = "/usr/local/bin/trnscrl-layer";
    if (!g_file_test(layer_bin, G_FILE_TEST_IS_EXECUTABLE)) {
        fprintf(stderr, "trnscrb-shell: trnscrl-layer not found at %s, using GTK fallback\n",
                layer_bin);
        return -1;
    }

    /* Create anonymous pipe with close-on-exec for both ends. */
    int pipefd[2];
    if (pipe2(pipefd, O_CLOEXEC) != 0) {
        perror("trnscrb-shell: pipe2");
        return -1;
    }

    pid_t pid = fork();
    if (pid < 0) {
        perror("trnscrb-shell: fork");
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        /* Child: pipe read end -> stdin, then exec. */
        close(pipefd[1]);
        if (pipefd[0] != STDIN_FILENO) {
            dup2(pipefd[0], STDIN_FILENO);
            close(pipefd[0]);
        }
        execv(layer_bin, (char *const[]) { (char *)layer_bin, NULL });
        perror("trnscrb-shell: exec trnscrl-layer");
        _exit(1);
    }

    /* Parent: close read end, store write end. */
    close(pipefd[0]);
    shell->layer_pipe = pipefd[1];
    fprintf(stderr, "trnscrb-shell: spawned trnscrl-layer (pid=%d, pipe=%d)\n",
            pid, pipefd[1]);
    return 0;
}

static int layer_debug_fd = -1;

static void
send_layer_state(Shell *shell, const char *daemon_state) {
    if (shell->layer_pipe < 0) return;
    
    /* trnscrl-layer protocol: "state <0|1> [label]" */
    gboolean dictating = strcmp(daemon_state, "dictating") == 0;
    int new_state = dictating ? 1 : 0;
    if (new_state == shell->layer_daemon_state) return;
    shell->layer_daemon_state = new_state;
    
    /* Write debug to file, bypass journald suppression */
    if (layer_debug_fd < 0) {
        const char *tmp = getenv("XDG_RUNTIME_DIR");
        char path[256];
        if (tmp && *tmp) snprintf(path, sizeof(path), "%s/layer-debug.log", tmp);
        else snprintf(path, sizeof(path), "/tmp/layer-debug.log");
        layer_debug_fd = open(path, O_WRONLY|O_CREAT|O_TRUNC, 0644);
    }
    char dbg[512];
    int dbg_len = snprintf(dbg, sizeof(dbg), "send_layer: %s -> %d (pipe=%d)\n",
            daemon_state ? daemon_state : "NULL", new_state, shell->layer_pipe);
    write(layer_debug_fd, dbg, dbg_len);
    
    char line[256];
    snprintf(line, sizeof(line), "state %d\n", new_state);
    
    ssize_t n = write(shell->layer_pipe, line, strlen(line));
    if (layer_debug_fd >= 0) {
        char dbg2[128];
        int dbg2_len = snprintf(dbg2, sizeof(dbg2), "wrote %zd bytes to pipe\n", n);
        write(layer_debug_fd, dbg2, dbg2_len);
    }
    if (n < 0) {
        fprintf(stderr, "trnscrb-shell: write to trnscrl-layer pipe failed: %s\n",
                strerror(errno));
        /* Mark pipe as closed so we stop sending. */
        close(shell->layer_pipe);
        shell->layer_pipe = -1;
    }
}

static void
close_trnscrl_layer(Shell *shell) {
    if (shell->layer_pipe > 0) {
        close(shell->layer_pipe);
        shell->layer_pipe = -1;
    }
}

static void connect_daemon(Shell *shell);
static void schedule_reconnect(Shell *shell);

static gboolean on_incoming(GSocket *socket, GIOCondition condition, gpointer user_data) {
    Shell *shell = user_data;
    /* The daemon coalesces lines per packet (the subscribe ack and the
     * status reply arrive together), so read until the non-blocking stream
     * reports would-block; stopping after one line drops the rest. */
    for (;;) {
        GError *error = NULL;
        char *line = g_data_input_stream_read_line(shell->in, NULL, NULL, &error);
        if (!line) {
            gboolean would_block = error != NULL
                && g_error_matches(error, G_IO_ERROR, G_IO_ERROR_WOULD_BLOCK);
            if (error) g_error_free(error);
            if (would_block) break;
            /* EOF or a real error: the daemon restarted or died. The
             * shell is a long-running service, so re-subscribe once the
             * socket comes back instead of staying deaf forever. */
            schedule_reconnect(shell);
            return G_SOURCE_REMOVE;
        }

        char *state = json_field(line, "state");
        if (state) {
            apply_state(shell, state);
            g_free(state);
        }
        char *meeting = json_field(line, "meeting");
        /* Meeting name is only shown in the old control panel — no-op. */
        if (meeting) g_free(meeting);
        g_free(line);
    }
    return G_SOURCE_CONTINUE;
}

static void connect_daemon(Shell *shell) {
    const char *runtime = g_getenv("XDG_RUNTIME_DIR");
    if (runtime && *runtime)
        snprintf(shell->socket_path, sizeof(shell->socket_path), "%s/trnscrb.sock", runtime);
    else
        snprintf(shell->socket_path, sizeof(shell->socket_path), "%s/.config/trnscrb/daemon.sock",
                 g_get_home_dir());

    GSocketAddress *address = g_unix_socket_address_new(shell->socket_path);
    GError *error = NULL;
    shell->connection = g_socket_client_connect(shell->client, G_SOCKET_CONNECTABLE(address),
                                                NULL, &error);
    g_object_unref(address);
    if (!shell->connection) {
        /* The only observable symptom of a dead daemon is a HUD that
         * never shows anything — log the cause to stderr. */
        fprintf(stderr, "trnscrb-shell: daemon connect failed (%s): %s\n",
                shell->socket_path, error ? error->message : "unknown");
        if (error) g_error_free(error);
        schedule_reconnect(shell);
        return;
    }

    GInputStream *base = g_io_stream_get_input_stream(G_IO_STREAM(shell->connection));
    shell->in = g_data_input_stream_new(base);
    GSocket *socket = g_socket_connection_get_socket(shell->connection);
    g_socket_set_blocking(socket, FALSE);
    GSource *source = g_socket_create_source(socket, G_IO_IN, NULL);
    g_source_set_callback(source, (GSourceFunc)on_incoming, shell, NULL);
    g_source_attach(source, NULL);

    send_command(shell, "{\"cmd\":\"subscribe\"}");
    send_command(shell, "{\"cmd\":\"status\"}");
}

static gboolean reconnect_daemon(gpointer user_data) {
    Shell *shell = user_data;
    shell->reconnect_id = 0;
    connect_daemon(shell);
    return G_SOURCE_REMOVE;
}

static void schedule_reconnect(Shell *shell) {
    if (shell->connection) {
        g_clear_object(&shell->connection);
    }
    if (shell->in) {
        g_clear_object(&shell->in);
    }
    if (shell->reconnect_id == 0)
        shell->reconnect_id = g_timeout_add_seconds(2, reconnect_daemon, shell);
}

/* Button callbacks: no-op — the main window no longer exists.
     * Dictation is triggered via the PTT key or the CLI. */
    /* static void on_start(GtkButton *button, gpointer user_data) { ... } */
    /* static void on_dictate(GtkButton *button, gpointer user_data) { ... } */

/* CSS generated from the spec values the shell already loaded — the HUD pill
 * keeps the macOS geometry and colours without a second hardcoded copy. */
static void build_css(Shell *shell) {
    /* The window is transparent in both modes — the pill box carries the
     * background, so the layer surface's inset strip (and the plain
     * window's rounded corners) stay clear. In layer mode the compositor
     * rule adds a blur behind the window, so the pill background goes
     * semi-transparent and frosts what is behind it. */
    char bg_css[16];
    const char *bg = shell->hud_bg;
    if (shell->hud_is_layer && shell->hud_bg[0] == '#' &&
        (strlen(shell->hud_bg) == 7 || strlen(shell->hud_bg) == 9))
        snprintf(bg_css, sizeof(bg_css), "%.7s99", shell->hud_bg);
    else
        g_strlcpy(bg_css, shell->hud_bg, sizeof(bg_css));
    char *css = g_strdup_printf(
        "window { background: transparent; color: %s; }"
        "label { color: %s; font-family: 'Inter', sans-serif; }"
        ".hud { background: %s; border-radius: %.0fpx;"
        "       border: %.0fpx solid %s; padding: 10px 18px; }"
        ".hud label { font-size: %.0fpx; }"
        ".dot { color: %s; font-size: 1.6em; }",
        shell->label_color,
        shell->label_color,
        bg_css, shell->corner_radius,
        shell->border_width, shell->border_color,
        shell->font_size,
        shell->dot_color);
    GtkCssProvider *provider = gtk_css_provider_new();
    /* load_from_string replaced load_from_data in 4.14 and both share the
     * signature; prefer the newer one when the GTK build has it. */
    void (*load_css)(GtkCssProvider *, const char *, gssize) =
        (void (*)(GtkCssProvider *, const char *, gssize))
            dlsym(RTLD_DEFAULT, "gtk_css_provider_load_from_string");
    if (!load_css)
        load_css = (void (*)(GtkCssProvider *, const char *, gssize))
            dlsym(RTLD_DEFAULT, "gtk_css_provider_load_from_data");
    if (load_css) load_css(provider, css, -1);
    gtk_style_context_add_provider_for_display(
        gdk_display_get_default(), GTK_STYLE_PROVIDER(provider),
        GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(provider);
    g_free(css);
}

static void on_activate(GtkApplication *app, gpointer user_data) {
    Shell *shell = user_data;
    load_spec(shell);
    build_css(shell);

    /* Main window: the macOS app has no visible window (menu-bar only).
     * On Linux we also skip it — the HUD pill (layer-shell) and the
     * daemon+CLI are the full experience. The old control panel was
     * just a dead-end port of macOS menu-state, and now it just
     * draws a tiled 320×150 rectangle. */
    /* shell->window = gtk_application_window_new(app); */
    /* gtk_window_set_title(GTK_WINDOW(shell->window), "Trnscrb"); */
    /* gtk_window_set_default_size(GTK_WINDOW(shell->window), 320, 150); */

    /* GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10); */
    /* gtk_widget_set_margin_top(box, 16); */
    /* gtk_widget_set_margin_bottom(box, 16); */
    /* gtk_widget_set_margin_start(box, 16); */
    /* gtk_widget_set_margin_end(box, 16); */
    /* gtk_window_set_child(GTK_WINDOW(shell->window), box); */

    /* shell->state_label = gtk_label_new(shell->s_idle); */
    /* gtk_widget_add_css_class(shell->state_label, "state"); */
    /* gtk_box_append(GTK_BOX(box), shell->state_label); */

    /* shell->meeting_label = gtk_label_new(""); */
    /* gtk_box_append(GTK_BOX(box), shell->meeting_label); */

    /* GtkWidget *row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8); */
    /* shell->start_button = gtk_button_new_with_label(shell->s_start); */
    /* GtkWidget *dictate = gtk_button_new_with_label(shell->s_dictation); */
    /* g_signal_connect(shell->start_button, "clicked", G_CALLBACK(on_start), shell); */
    /* g_signal_connect(dictate, "clicked", G_CALLBACK(on_dictate), shell); */
    /* gtk_box_append(GTK_BOX(row), shell->start_button); */
    /* gtk_box_append(GTK_BOX(row), dictate); */
    /* gtk_box_append(GTK_BOX(box), row); */

    /* HUD: the same pill the macOS app draws, centred at the bottom.
     * Preferred path: the process runs with liblayer-shell-preload.so
     * LD_PRELOADed (relaunch_with_layer_preload), which turns this window
     * into a TOP-layer surface anchored to the bottom edge; the window is
     * then width × (pill + bottomInset) with the pill on top and a
     * transparent strip below. Fallback: a plain window the compositor
     * rule (class + title "trnscrb-hud") floats and pins bottom-centre.
     * In both modes the window stays mapped at all times — only the pill
     * content toggles, so the layer surface is created once and never
     * destroyed. */
    shell->hud_is_layer = layer_preload_active();
    if (display_is_wayland() && !shell->hud_is_layer)
        relaunch_with_layer_preload(shell);
    shell->hud = gtk_application_window_new(shell->app);
    /* The layer run uses a distinct title so the compositor's plain-window
     * rule (class + title "trnscrb-hud") does not fight the layer
     * surface's geometry. */
    gtk_window_set_title(GTK_WINDOW(shell->hud),
                         shell->hud_is_layer ? "trnscrb-hud-layer" : "trnscrb-hud");
    gtk_window_set_decorated(GTK_WINDOW(shell->hud), FALSE);
    gtk_window_set_default_size(
        GTK_WINDOW(shell->hud), (int)shell->hud_width,
        (int)(shell->hud_height + (shell->hud_is_layer ? shell->bottom_inset : 0)));
    GtkWidget *hud_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    gtk_widget_add_css_class(hud_box, "hud");
    GtkWidget *dot = gtk_label_new("\xE2\x97\x8F");
    gtk_widget_add_css_class(dot, "dot");
    shell->hud_dot = dot;
    shell->hud_label = gtk_label_new(shell->s_listening);
    gtk_box_append(GTK_BOX(hud_box), dot);
    gtk_box_append(GTK_BOX(hud_box), shell->hud_label);
    shell->hud_pill = hud_box;
    if (shell->hud_is_layer) {
        /* Pill on top, transparent strip below it carries the inset. The
         * window spans the full output width (stretched layer surface), so
         * centre the natural-width pill. */
        gtk_widget_set_halign(hud_box, GTK_ALIGN_CENTER);
        GtkWidget *vbox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
        gtk_box_append(GTK_BOX(vbox), hud_box);
        GtkWidget *filler = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
        gtk_widget_set_vexpand(filler, TRUE);
        gtk_box_append(GTK_BOX(vbox), filler);
        gtk_window_set_child(GTK_WINDOW(shell->hud), vbox);
    } else {
        gtk_window_set_child(GTK_WINDOW(shell->hud), hud_box);
    }

    gtk_widget_set_visible(shell->hud, TRUE);
    gtk_window_present(GTK_WINDOW(shell->hud));
    fprintf(stderr, "trnscrb-shell: wayland=%d layer=%d\n",
            display_is_wayland(), shell->hud_is_layer);

    /* Spawn trnscrl-layer subprocess for the HUD pill.
     * Hyprland 0.57 freezes scaled dmabuf layer surfaces;
     * trnscrl-layer uses wl_shm at scale=1 (proven by waybar).
     * The GTK window stays mapped; only its content is hidden. */
    if (shell->hud_is_layer) {
        if (spawn_trnscrl_layer(shell) == 0) {
            /* trnscrl-layer handles the HUD — hide GTK pill content. */
            gtk_widget_set_opacity(shell->hud_pill, 0.0);
            fprintf(stderr, "trnscrb-shell: trnscrl-layer active, GTK pill hidden\n");
        } else {
            /* Fallback to GTK layer surface (will likely freeze on Hyprland 0.57). */
            fprintf(stderr, "trnscrb-shell: trnscrl-layer not available, using GTK fallback\n");
        }
    }

    shell->client = g_socket_client_new();
    connect_daemon(shell);

    /* No main window to present — the daemon owns the session; the HUD
     * pill (layer-shell) and the CLI/daemon are the user interface. */
    /* gtk_window_present(GTK_WINDOW(shell->window)); */
}

int main(int argc, char **argv) {
    if (argc > 0)
        g_argv0 = argv[0];
    /* Force scale=1 to avoid Hyprland 0.57 freeze on scaled layer
     * surfaces. Hyprland stops presenting frames after the first
     * commit when the buffer is scaled (viewport or buffer_scale).
     * GTK auto-detects display scale (2x on HiDPI) and creates a
     * scaled buffer — we override to 1 so buffers are unscaled. */
    setenv("GDK_SCALE", "1", 1);
    Shell shell = { .layer_pipe = -1, .layer_daemon_state = -1 };
    shell.state = g_strdup("idle");
    GtkApplication *app = gtk_application_new("com.hivenet.trnscrb", G_APPLICATION_DEFAULT_FLAGS);
    shell.app = app;
    g_signal_connect(app, "activate", G_CALLBACK(on_activate), &shell);
    int status = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    return status;
}