#pragma once

#if defined(_WIN32) || defined(__CYGWIN__)
    #if defined(IMGKIT_BUILDING)
        #define IMGKIT_API __declspec(dllexport)
    #else
        #define IMGKIT_API __declspec(dllimport)
    #endif
#else
    #define IMGKIT_API __attribute__((visibility("default")))
#endif
