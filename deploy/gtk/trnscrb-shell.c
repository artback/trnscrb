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
#include <gtk/gtk.h>
#include <gio/gunixsocketaddress.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <dlfcn.h>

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
    GtkWidget *hud_label;
    GSocketClient *client;
    GSocketConnection *connection;
    GDataInputStream *in;
    guint reconnect_id;
    char socket_path[512];
    char *state;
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

/* Layer Shell (Wayland only). When the compositor speaks
 * zwlr_layer_shell_v1 the HUD becomes a TOP-layer surface anchored to the
 * bottom edge: the compositor centres it horizontally and the margin pushes
 * it up by bottomInset — the same geometry the macOS pill draws, with no
 * per-compositor config. Multi-display: the monitor is left to the
 * compositor (NULL), which places the surface on the output the user is
 * working on — Hyprland uses the last-focused monitor, wlroots the focused
 * one — mirroring macOS's NSScreen.main.
 *
 * The library is dlopened rather than linked so an X11 session without it
 * still runs the shell; the plain-window fallback above covers the
 * no-layer-shell case on Wayland too. */
typedef void (*ls_init_fn)(GtkWindow *);
typedef void (*ls_ns_fn)(GtkWindow *, const char *);
typedef void (*ls_layer_fn)(GtkWindow *, int);
typedef void (*ls_anchor_fn)(GtkWindow *, int, gboolean);
typedef void (*ls_margin_fn)(GtkWindow *, int, int);
typedef gboolean (*ls_supported_fn)(void);

/* gtk4-layer-shell enum values (stable in the library's public ABI):
 * layers BACKGROUND=0 BOTTOM=1 TOP=2 OVERLAY=3; edges LEFT=0 RIGHT=1
 * TOP=2 BOTTOM=3. */
#define LS_LAYER_TOP 2
#define LS_EDGE_BOTTOM 3

typedef struct {
    ls_init_fn init;
    ls_ns_fn set_namespace;
    ls_layer_fn set_layer;
    ls_anchor_fn set_anchor;
    ls_margin_fn set_margin;
    ls_supported_fn is_supported;
} LayerShell;

static LayerShell layer_shell = {0};

/* GDK4 has no gdk_display_is_wayland — the backend is identified by the
 * display name ("wayland-1", "wayland-N"). */
static gboolean display_is_wayland(void) {
    GdkDisplay *display = gdk_display_get_default();
    if (!display) return FALSE;
    const char *name = gdk_display_get_name(display);
    return name && g_str_has_prefix(name, "wayland");
}

/* Must run before the HUD window is realized (it is created hidden, so
 * this holds). Returns TRUE when the HUD is now a layer surface. */
static gboolean init_layer_hud(Shell *shell) {
    void *handle = dlopen("libgtk4-layer-shell.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!handle) handle = dlopen("libgtk4-layer-shell.so", RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "trnscrb-shell: layer dlopen failed: %s\n", dlerror());
        return FALSE;
    }

    layer_shell.init = (ls_init_fn)dlsym(handle, "gtk_layer_init_for_window");
    layer_shell.set_namespace = (ls_ns_fn)dlsym(handle, "gtk_layer_set_namespace");
    layer_shell.set_layer = (ls_layer_fn)dlsym(handle, "gtk_layer_set_layer");
    layer_shell.set_anchor = (ls_anchor_fn)dlsym(handle, "gtk_layer_set_anchor");
    layer_shell.set_margin = (ls_margin_fn)dlsym(handle, "gtk_layer_set_margin");
    layer_shell.is_supported = (ls_supported_fn)dlsym(handle, "gtk_layer_is_supported");
    if (!layer_shell.init || !layer_shell.is_supported) {
        fprintf(stderr, "trnscrb-shell: layer symbol missing (init=%p supported=%p)\n",
                (void *)layer_shell.init, (void *)layer_shell.is_supported);
        return FALSE;
    }
    if (!layer_shell.is_supported()) {
        fprintf(stderr, "trnscrb-shell: layer not supported by compositor\n");
        return FALSE;
    }

    layer_shell.init(GTK_WINDOW(shell->hud));
    if (layer_shell.set_namespace)
        layer_shell.set_namespace(GTK_WINDOW(shell->hud), "trnscrb-hud");
    if (layer_shell.set_layer)
        layer_shell.set_layer(GTK_WINDOW(shell->hud), LS_LAYER_TOP);
    layer_shell.set_anchor(GTK_WINDOW(shell->hud), LS_EDGE_BOTTOM, TRUE);
    layer_shell.set_margin(GTK_WINDOW(shell->hud), LS_EDGE_BOTTOM,
                           (int)shell->bottom_inset);
    return TRUE;
}

/* gtk4-layer-shell's libwayland shim only intercepts requests when its
 * wl_proxy_marshal_array_flags / wl_proxy_destroy definitions resolve ahead
 * of libwayland-client's — i.e. when the library is linked before it or
 * LD_PRELOADed. We dlopen it after GTK has already loaded libwayland-client,
 * so gtk_layer_is_supported() reports false on every launch and the HUD
 * falls back to a plain window. The library's own remedy is LD_PRELOAD,
 * which a binary cannot set for itself — so relaunch once, with the library
 * preloaded, and try again. The guard env var makes the relaunch a single
 * step; when the library is absent the candidates miss and the plain-window
 * fallback stands. */
static char *g_argv0 = "trnscrb-shell";

static void relaunch_with_layer_preload(void) {
    if (g_getenv("TRNSCRB_LAYER_RELAUNCH"))
        return;
    const char *candidates[] = {
        "/usr/lib/libgtk4-layer-shell.so.0",
        "/usr/lib64/libgtk4-layer-shell.so.0",
        "/usr/local/lib/libgtk4-layer-shell.so.0",
    };
    for (gsize i = 0; i < G_N_ELEMENTS(candidates); i++) {
        if (!g_file_test(candidates[i], G_FILE_TEST_IS_REGULAR))
            continue;
        const char *existing = g_getenv("LD_PRELOAD");
        char *preload = existing && *existing
            ? g_strdup_printf("%s:%s", existing, candidates[i])
            : g_strdup(candidates[i]);
        fprintf(stderr,
                "trnscrb-shell: layer-shell shim inactive; relaunching with LD_PRELOAD=%s\n",
                preload);
        g_setenv("LD_PRELOAD", preload, TRUE);
        g_setenv("TRNSCRB_LAYER_RELAUNCH", "1", TRUE);
        g_free(preload);
        execl("/proc/self/exe", g_argv0, (char *)NULL);
        fprintf(stderr, "trnscrb-shell: relaunch failed: %s\n", strerror(errno));
        return; /* one attempt, then fall back to the plain window */
    }
}

static void apply_state(Shell *shell, const char *state) {
    g_free(shell->state);
    shell->state = g_strdup(state ? state : "idle");

    /* HUD pill updates only (the main window no longer exists). */
    gboolean dictating = strcmp(shell->state, "dictating") == 0;
    fprintf(stderr, "trnscrb-shell: state -> %s (layer=%d)\n",
            shell->state, shell->hud_is_layer);
    gtk_widget_set_visible(shell->hud, dictating);
    if (dictating)
        gtk_window_present(GTK_WINDOW(shell->hud));
    if (shell->hud_label) {
        const char *human = shell->s_idle;
        if (strcmp(shell->state, "recording") == 0) human = shell->s_recording;
        else if (strcmp(shell->state, "dictating") == 0) human = shell->s_listening;
        else if (strcmp(shell->state, "transcribing") == 0) human = shell->s_transcribing;
        gtk_label_set_text(GTK_LABEL(shell->hud_label), human);
    }
    if (dictating && !shell->hud_is_layer)
        position_hud(shell);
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
    /* GTK CSS takes #RRGGBBAA directly; the window wants the solid base
     * colour (strip the alpha digit) so it does not render translucent. */
    char *window_bg = g_strndup(shell->hud_bg, 7);
    char *css = g_strdup_printf(
        "window { background: %s; color: %s; }"
        "label { color: %s; font-family: 'Inter', sans-serif; }"
        ".hud { background: %s; border-radius: %.0fpx;"
        "       border: %.0fpx solid %s; padding: 10px 18px; }"
        ".hud label { font-size: %.0fpx; }"
        ".dot { color: %s; font-size: 1.6em; }",
        window_bg, shell->label_color,
        shell->label_color,
        shell->hud_bg, shell->corner_radius,
        shell->border_width, shell->border_color,
        shell->font_size,
        shell->dot_color);
    g_free(window_bg);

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

/* TEMP DIAG: HUD lifecycle — find out what destroys the window. */
static void hud_diag_destroy(GtkWidget *w, gpointer u) {
    fprintf(stderr, "trnscrb-shell: DIAG hud window destroyed\n");
}
static void hud_diag_close_request(GtkWidget *w, gpointer u) {
    fprintf(stderr, "trnscrb-shell: DIAG hud close-request\n");
}
static void hud_diag_visible(GObject *o, GParamSpec *ps, gpointer u) {
    fprintf(stderr, "trnscrb-shell: DIAG hud visible=%d mapped=%d\n",
            gtk_widget_get_visible(GTK_WIDGET(o)),
            gtk_widget_get_mapped(GTK_WIDGET(o)));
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
     * Preferred path: a layer-shell surface (init_layer_hud), which the
     * compositor places bottom-centre of the active monitor with no
     * config. Fallback: a plain window whose title is a compositor rule
     * hook — Hyprland cannot position Wayland windows for us, so the
     * desktop config (windowrule on class + this title) floats it and
     * pins it bottom-centre. It is an application window (not a bare
     * gtk_window_new) so its Wayland class is the app id, which the
     * compositor rule matches. */
    shell->hud = gtk_application_window_new(shell->app);
    gtk_window_set_title(GTK_WINDOW(shell->hud), "trnscrb-hud");
    gtk_window_set_decorated(GTK_WINDOW(shell->hud), FALSE);
    /* No main window to be transient for — the HUD lives on its own. */
    /* gtk_window_set_transient_for(GTK_WINDOW(shell->hud), GTK_WINDOW(shell->window)); */
    gtk_window_set_default_size(GTK_WINDOW(shell->hud),
                                (int)shell->hud_width, (int)shell->hud_height);
    GtkWidget *hud_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    gtk_widget_add_css_class(hud_box, "hud");
    GtkWidget *dot = gtk_label_new("\xE2\x97\x8F");
    gtk_widget_add_css_class(dot, "dot");
    shell->hud_label = gtk_label_new(shell->s_listening);
    gtk_box_append(GTK_BOX(hud_box), dot);
    gtk_box_append(GTK_BOX(hud_box), shell->hud_label);
    gtk_window_set_child(GTK_WINDOW(shell->hud), hud_box);

    /* TEMP DIAG: HUD lifecycle — find out what destroys the window. */
    g_signal_connect(shell->hud, "destroy", G_CALLBACK(hud_diag_destroy), shell);
    g_signal_connect(shell->hud, "close-request", G_CALLBACK(hud_diag_close_request), shell);
    g_signal_connect(shell->hud, "notify::visible", G_CALLBACK(hud_diag_visible), shell);

    gtk_widget_set_visible(shell->hud, TRUE); /* TEMP DIAG: map at startup */

    if (display_is_wayland())
        shell->hud_is_layer = init_layer_hud(shell);
    if (display_is_wayland() && !shell->hud_is_layer)
        relaunch_with_layer_preload();
    /* Presenting is what maps a never-shown toplevel (set_visible alone does
     * not realize it); the layer surface is created when the window's
     * xdg_surface is set. Keep the diagnostic visible flag for now. */
    if (shell->hud_is_layer)
        gtk_window_present(GTK_WINDOW(shell->hud));
    fprintf(stderr, "trnscrb-shell: wayland=%d layer=%d\n",
            display_is_wayland(), shell->hud_is_layer);

    shell->client = g_socket_client_new();
    connect_daemon(shell);

    /* No main window to present — the daemon owns the session; the HUD
     * pill (layer-shell) and the CLI/daemon are the user interface. */
    /* gtk_window_present(GTK_WINDOW(shell->window)); */
}

int main(int argc, char **argv) {
    if (argc > 0)
        g_argv0 = argv[0];
    Shell shell = {0};
    shell.state = g_strdup("idle");
    GtkApplication *app = gtk_application_new("com.hivenet.trnscrb", G_APPLICATION_DEFAULT_FLAGS);
    shell.app = app;
    g_signal_connect(app, "activate", G_CALLBACK(on_activate), &shell);
    int status = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    return status;
}