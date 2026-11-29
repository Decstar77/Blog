#include "core/rt_assets.h"

#include <filesystem>

namespace fs = std::filesystem;

/*
==========================
Locate the assets/ folder by probing CWD parents and compile-time fallback
==========================
*/
std::string assets_root() {
    static std::string cached;
    if ( !cached.empty() ) {
        return cached;
    }

    std::error_code ec;
    fs::path cur = fs::current_path( ec );
    for ( int depth = 0; depth < 6 && !cur.empty(); ++depth ) {
        fs::path candidate = cur / "assets";
        if ( fs::exists( candidate, ec ) && fs::is_directory( candidate, ec ) ) {
            cached = candidate.generic_string();
            return cached;
        }
        fs::path parent = cur.parent_path();
        if ( parent == cur ) {
            break;
        }
        cur = parent;
    }

#ifdef RT_SOURCE_ASSETS_DIR
    {
        fs::path fallback = fs::path( RT_SOURCE_ASSETS_DIR );
        if ( fs::exists( fallback, ec ) && fs::is_directory( fallback, ec ) ) {
            cached = fallback.generic_string();
            return cached;
        }
    }
#endif

    cached = "assets";
    return cached;
}

/*
==========================
==========================
*/
std::string assets_path( const char * relPath ) {
    fs::path p = fs::path( assets_root() ) / relPath;
    return p.generic_string();
}

/*
==========================
==========================
*/
bool assets_file_exists( const char * relPath ) {
    std::error_code ec;
    fs::path p = fs::path( assets_root() ) / relPath;
    return fs::exists( p, ec ) && fs::is_regular_file( p, ec );
}
