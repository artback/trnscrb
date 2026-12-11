#include "TrnscrbObjC.h"
#import <Foundation/Foundation.h>

int trnscrb_catch_objc(
    TrnscrbWorkFn work,
    void *workContext,
    TrnscrbExceptionFn onException,
    void *excContext
) {
    @try {
        work(workContext);
        return 0;
    } @catch (NSException *ex) {
        if (onException != NULL) {
            onException(excContext, ex.name.UTF8String, ex.reason.UTF8String);
        }
        return 1;
    }
}