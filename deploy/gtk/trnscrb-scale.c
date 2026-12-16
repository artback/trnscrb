/* trnscrb-scale.c — force buffer_scale=1 for the HUD layer surface.
 *
 * GTK 4.24 determines display scale from the compositor (wp_fractional_scale
 * or wl_output), creating buffer_scale=2 on HiDPI displays. Hyprland 0.57
 * freezes the frame clock for scaled layer surfaces.
 *
 * This intercepts wp_fractional_scale_v1_add_listener to replace the
 * listener callback with one that forces scale=1 (1000 in thousandths). */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

struct wl_proxy;
struct wl_fractional_scale_v1;
struct wl_listener;

/* The callback type for fractional scale preferred_scale events.
 * scale is in thousandths (1000 = scale 1.0, 2000 = scale 2.0). */
typedef void (*preferred_scale_cb)(void *data,
                                    struct wl_fractional_scale_v1 *,
                                    uint32_t scale);

/* wp_fractional_scale_v1_listener struct (from the protocol XML). */
struct wp_fractional_scale_v1_listener {
    preferred_scale_cb preferred_scale;
};

/* Real add_listener function. */
static void (*real_add_listener)(struct wl_proxy *,
                                  const struct wp_fractional_scale_v1_listener *,
                                  void *user_data) = NULL;

/* Our wrapper callback — forces scale to 1 (1000 thousandths). */
static void
forced_preferred_scale_cb(void *data,
                          struct wl_fractional_scale_v1 *fractional_scale,
                          uint32_t scale)
{
    /* Force scale to 1 (1000 = 1.0x). Scale values are in
     * thousandths per the wp_fractional_scale protocol. */
    if (scale != 1000) {
        fprintf(stderr,
                "trnscrb-scale: fractional_scale(%u) -> 1000\n",
                scale);
    }
    scale = 1000;

    /* Call the original callback with forced scale.
     * The original callback is stored in `data`. */
    preferred_scale_cb orig_cb = (preferred_scale_cb)data;
    if (orig_cb)
        orig_cb(data, fractional_scale, scale);
}

/* Intercept wp_fractional_scale_v1_add_listener.
 * We modify the listener struct to replace the callback with
 * our wrapper that forces scale=1. */
void
wp_fractional_scale_v1_add_listener(struct wl_proxy *proxy,
                                     const struct wp_fractional_scale_v1_listener *listener,
                                     void *user_data)
{
    if (!real_add_listener) {
        real_add_listener = dlsym(RTLD_NEXT,
            "wp_fractional_scale_v1_add_listener");
    }
    if (!real_add_listener || !listener) {
        if (real_add_listener)
            real_add_listener(proxy, listener, user_data);
        return;
    }

    /* Check if this callback is from GTK's internal code.
     * GTK's callback is registered with a function pointer that
     * we can identify. We check if the callback pointer is from
     * GTK (we can use dladdr to check). */
    Dl_info info;
    int is_gtk = 0;
    if (dladdr(listener->preferred_scale, &info) && info.dli_sname) {
        /* GTK's internal callback has "_gdk" in its name. */
        if (strstr(info.dli_sname, "_gdk") ||
            strstr(info.dli_sname, "gdk_")) {
            is_gtk = 1;
        }
    }

    if (is_gtk) {
        /* Create a modified listener struct with our wrapper callback.
         * The wrapper callback will force scale=1 and forward to the
         * original GTK callback.
         *
         * We store the original callback pointer in user_data so the
         * wrapper can call it. */
        struct wp_fractional_scale_v1_listener modified = *listener;
        /* Replace the callback with our wrapper.
         * user_data is passed as the `data` argument to callbacks.
         * We need the original callback pointer — it's in `listener`.
         * The original GTK callback expects `user_data` as data.
         * We pass user_data as-is and let GTK call the original callback.
         *
         * But wait — our wrapper's `data` arg should point to the
         * original callback. The problem: we can't easily embed the
         * callback pointer in user_data without changing what GTK
         * expects.
         *
         * SIMPLER: just intercept the callback and force scale=1.
         * We don't need to forward to the original callback. We can
         * just do nothing (or a no-op). The GTK callback uses the
         * scale value to set buffer_scale_dirty. If we pass scale=1,
         * GTK will create an unscaled buffer.
         *
         * BUT: the GTK callback might store the scale in a struct
         * that we can't access. Let me look at this differently.
         *
         * ALTERNATIVE: Don't forward at all. Just force scale=1
         * before calling the real GTK callback. We can do this by
         * using a custom data pointer that contains both the
         * original user_data and a flag. */

        /* Create a wrapper that calls the ORIGINAL GTK callback
         * but with a modified scale. We store a pointer to a
         * modified data struct on the heap. */

        /* Save original user_data and callback. */
        typedef struct {
            void *orig_user_data;
            preferred_scale_cb orig_cb;
        } wrapper_data_t;

        wrapper_data_t *wrapper_data = malloc(sizeof(wrapper_data_t));
        if (!wrapper_data) {
            /* Fallback: call through unchanged */
            real_add_listener(proxy, listener, user_data);
            return;
        }
        wrapper_data->orig_user_data = user_data;
        wrapper_data->orig_cb = listener->preferred_scale;

        /* Create modified listener with our wrapper callback.
         * The wrapper receives wrapper_data as `data` and calls
         * the original callback with force-scaled value. */
        struct wp_fractional_scale_v1_listener modified_listener = {
            .preferred_scale = forced_preferred_scale_cb
        };

        /* Call the real add_listener with our modified listener.
         * We pass wrapper_data as user_data so the wrapper can
         * access the original callback. */
        real_add_listener(proxy, &modified_listener, wrapper_data);
    } else {
        /* Non-GTK callback — pass through unchanged */
        real_add_listener(proxy, listener, user_data);
    }
}