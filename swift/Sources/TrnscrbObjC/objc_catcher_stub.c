#include "TrnscrbObjC.h"

// Non-Apple stub: there is no Objective-C runtime to catch from, so the
// work simply runs. Keeps the target building on Linux CI.
int trnscrb_catch_objc(
    TrnscrbWorkFn work,
    void *workContext,
    TrnscrbExceptionFn onException,
    void *excContext
) {
    (void)onException;
    (void)excContext;
    work(workContext);
    return 0;
}