#pragma once

#include <string>

/*
===============================================================================
Runtime Asset Path Resolution (works from repo root or out/build/<preset>/)
===============================================================================
*/
std::string assets_root();
std::string assets_path( const char * relPath );
bool        assets_file_exists( const char * relPath );
