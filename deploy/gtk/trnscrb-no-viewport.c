#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct wl_proxy;
/* Only the first member is read; the full layout lives in libwayland. */
struct wl_interface {
    const char *name;
};
/* The real union is one word; the declaration only serves the signature. */
union wl_argument {
    union {
        int32_t i;
        uint32_t u;
        char *s;
        const void *o;
    };
};

struct wl_proxy *
wl_proxy_marshal_array_flags(struct wl_proxy *proxy, uint32_t opcode,
                             const struct wl_interface *new_interface,
                             uint32_t new_version, uint32_t flags,
                             union wl_argument *args, void **new_id);

/* Hyprland 0.57 stops presenting anchored layer surfaces after their
 * first commit (frame callbacks stop, matching quickshell#1130).
 * The one working client on that compositor (waybar) is an older GTK
 * that never binds these globals; hiding them keeps GDK on the
 * wl_surface.set_buffer_scale path without viewport/presentation/
 * fractional-scale bookkeeping. */
static const char *const blocked_globals[] = {
    "wp_viewporter",
    "wp_presentation",
    "wp_fractional_scale_manager",
};

struct wl_proxy *
wl_proxy_marshal_array_flags(struct wl_proxy *proxy, uint32_t opcode,
                             const struct wl_interface *new_interface,
                             uint32_t new_version, uint32_t flags,
                             union wl_argument *args, void **new_id)
{
    static struct wl_proxy *(*real)(struct wl_proxy *, uint32_t,
                                    const struct wl_interface *, uint32_t,
                                    uint32_t, union wl_argument *,
                                    void **) = NULL;
    if (!real)
        real = dlsym(RTLD_NEXT, "wl_proxy_marshal_array_flags");
    /* wl_registry.bind is opcode 0; the bound interface arrives as
     * new_interface, so never read args (other opcode-0 requests, e.g.
     * zxdg_output_manager.get_xdg_output, put an object pointer there). */
    if (opcode == 0 && new_interface && new_interface->name) {
        for (unsigned i = 0; i < sizeof(blocked_globals) /
                                     sizeof(blocked_globals[0]); i++) {
            if (strcmp(new_interface->name, blocked_globals[i]) == 0) {
                fprintf(stderr, "trnscrb-no-viewport: blocked %s bind\n",
                        blocked_globals[i]);
                if (new_id)
                    *new_id = NULL;
                return NULL;
            }
        }
    }
    return real(proxy, opcode, new_interface, new_version, flags, args,
                new_id);
}