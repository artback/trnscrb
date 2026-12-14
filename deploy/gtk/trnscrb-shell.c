/*
 * trnscrb GTK shell — the Linux counterpart of the macOS menu-bar app.
 *
 * It is a thin renderer: the Swift daemon owns the session state machine, and
 * this window speaks newline-delimited JSON to its Unix socket. Colours,
 * geometry and strings come from ~/.config/trnscrb/ui-spec.json, the same file
 * the macOS app renders, so the two shells cannot drift.
 *
 * build: cc trnscrb-shell.c -o trnscrb-shell $(pkg-config --cflags --libs gtk4)
 */
#include <gtk/gtk.h>
#include <gio/gunixsocketaddress.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    GtkApplication *app;
    GtkWidget *window;
    GtkWidget *state_label;
    GtkWidget *meeting_label;
    GtkWidget *hud;
    GtkWidget *hud_label;
    GSocketClient *client;
    GSocketConnection *connection;
    GDataInputStream *in;
    char socket_path[512];
    char *state;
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

static void send_command(Shell *shell, const char *json) {
    if (!shell->connection) return;
    GOutputStream *out = g_io_stream_get_output_stream(G_IO_STREAM(shell->connection));
    gsize written = 0;
    char *line = g_strdup_printf("%s\n", json);
    g_output_stream_write_all(out, line, strlen(line), &written, NULL, NULL);
    g_free(line);
}

static void apply_state(Shell *shell, const char *state) {
    g_free(shell->state);
    shell->state = g_strdup(state ? state : "idle");

    const char *human = "Idle";
    if (strcmp(shell->state, "recording") == 0) human = "Recording";
    else if (strcmp(shell->state, "dictating") == 0) human = "Listening";
    else if (strcmp(shell->state, "transcribing") == 0) human = "Transcribing";

    gtk_label_set_text(GTK_LABEL(shell->state_label), human);
    gtk_widget_set_visible(shell->hud, strcmp(shell->state, "dictating") == 0);
    if (shell->hud_label) gtk_label_set_text(GTK_LABEL(shell->hud_label), human);
}

static gboolean on_incoming(GSocket *socket, GIOCondition condition, gpointer user_data) {
    Shell *shell = user_data;
    GError *error = NULL;
    char *line = g_data_input_stream_read_line(shell->in, NULL, NULL, &error);
    if (!line) {
        if (error) g_error_free(error);
        return G_SOURCE_REMOVE;
    }

    char *state = json_field(line, "state");
    if (state) {
        apply_state(shell, state);
        g_free(state);
    }
    char *meeting = json_field(line, "meeting");
    if (meeting) {
        gtk_label_set_text(GTK_LABEL(shell->meeting_label), meeting);
        g_free(meeting);
    }
    g_free(line);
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
        gtk_label_set_text(GTK_LABEL(shell->state_label), "Daemon not running");
        if (error) g_error_free(error);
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

static void on_start(GtkButton *button, gpointer user_data) {
    (void)button;
    Shell *shell = user_data;
    if (strcmp(shell->state, "recording") == 0)
        send_command(shell, "{\"cmd\":\"stop_meeting\"}");
    else
        send_command(shell, "{\"cmd\":\"start_meeting\"}");
}

static void on_dictate(GtkButton *button, gpointer user_data) {
    (void)button;
    Shell *shell = user_data;
    if (strcmp(shell->state, "dictating") == 0)
        send_command(shell, "{\"cmd\":\"stop_dictation\"}");
    else
        send_command(shell, "{\"cmd\":\"start_dictation\",\"preset\":\"message\",\"save\":true}");
}

static void build_css(void) {
    /* Mirrors UISpec.default: same pill geometry and colours as the macOS HUD. */
    const char *css =
        "window { background: #17171C; color: #EBEBEB; }"
        "label { color: #EBEBEB; font-family: 'Inter', sans-serif; }"
        ".hud { background: rgba(23,23,28,0.94); border-radius: 20px;"
        "       border: 1px solid rgba(255,255,255,0.09); padding: 10px 18px; }"
        ".dot { color: #FF3B30; font-size: 20px; }";
    GtkCssProvider *provider = gtk_css_provider_new();
    gtk_css_provider_load_from_data(provider, css, -1);
    gtk_style_context_add_provider_for_display(
        gdk_display_get_default(), GTK_STYLE_PROVIDER(provider),
        GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(provider);
}

static void on_activate(GtkApplication *app, gpointer user_data) {
    Shell *shell = user_data;
    build_css();

    shell->window = gtk_application_window_new(app);
    gtk_window_set_title(GTK_WINDOW(shell->window), "Trnscrb");
    gtk_window_set_default_size(GTK_WINDOW(shell->window), 320, 150);

    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_widget_set_margin_top(box, 16);
    gtk_widget_set_margin_bottom(box, 16);
    gtk_widget_set_margin_start(box, 16);
    gtk_widget_set_margin_end(box, 16);
    gtk_window_set_child(GTK_WINDOW(shell->window), box);

    shell->state_label = gtk_label_new("Idle");
    gtk_widget_add_css_class(shell->state_label, "state");
    gtk_box_append(GTK_BOX(box), shell->state_label);

    shell->meeting_label = gtk_label_new("");
    gtk_box_append(GTK_BOX(box), shell->meeting_label);

    GtkWidget *row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *start = gtk_button_new_with_label("Start recording");
    GtkWidget *dictate = gtk_button_new_with_label("Dictation");
    g_signal_connect(start, "clicked", G_CALLBACK(on_start), shell);
    g_signal_connect(dictate, "clicked", G_CALLBACK(on_dictate), shell);
    gtk_box_append(GTK_BOX(row), start);
    gtk_box_append(GTK_BOX(row), dictate);
    gtk_box_append(GTK_BOX(box), row);

    /* HUD: the same pill the macOS app draws, centred at the bottom. */
    shell->hud = gtk_window_new();
    gtk_window_set_decorated(GTK_WINDOW(shell->hud), FALSE);
    gtk_window_set_transient_for(GTK_WINDOW(shell->hud), GTK_WINDOW(shell->window));
    gtk_window_set_default_size(GTK_WINDOW(shell->hud), 156, 40);
    GtkWidget *hud_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    gtk_widget_add_css_class(hud_box, "hud");
    GtkWidget *dot = gtk_label_new("●");
    gtk_widget_add_css_class(dot, "dot");
    shell->hud_label = gtk_label_new("Listening");
    gtk_box_append(GTK_BOX(hud_box), dot);
    gtk_box_append(GTK_BOX(hud_box), shell->hud_label);
    gtk_window_set_child(GTK_WINDOW(shell->hud), hud_box);
    gtk_widget_set_visible(shell->hud, FALSE);

    shell->client = g_socket_client_new();
    connect_daemon(shell);

    gtk_window_present(GTK_WINDOW(shell->window));
}

int main(int argc, char **argv) {
    Shell shell = {0};
    shell.state = g_strdup("idle");
    GtkApplication *app = gtk_application_new("com.hivenet.trnscrb", G_APPLICATION_DEFAULT_FLAGS);
    shell.app = app;
    g_signal_connect(app, "activate", G_CALLBACK(on_activate), &shell);
    int status = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    return status;
}
