// ObjC exception bridge for the Swift side.
//
// Swift cannot catch Objective-C exceptions, and on macOS an uncaught
// NSException on a non-main thread is silently swallowed by the system
// (HIServices suspends the thread with
// SOME_OTHER_THREAD_SWALLOWED_AT_LEAST_ONE_EXCEPTION) instead of crashing
// — the failure vanishes from every log. This C API lets Swift run a callback
// inside a real @try/@catch and surface the exception's name and reason.
//
// Plain C (function pointers, not ObjC blocks) so the target also compiles
// on Linux CI, where the implementation is a no-op pass-through.

#if defined(__cplusplus)
extern "C" {
#endif

typedef void (*TrnscrbWorkFn)(void *context);
typedef void (*TrnscrbExceptionFn)(void *context, const char *name, const char *reason);

/// Runs `work(workContext)` inside an Objective-C @try/@catch.
///
/// On normal completion returns 0. If an NSException is thrown,
/// `onException(excContext, name, reason)` is called (name/reason may be
/// NULL) and the function returns 1. The exception is swallowed. On
/// non-Apple platforms the work simply runs and 0 is returned.
int trnscrb_catch_objc(
    TrnscrbWorkFn work,
    void *workContext,
    TrnscrbExceptionFn onException,
    void *excContext
);

#if defined(__cplusplus)
}
#endif