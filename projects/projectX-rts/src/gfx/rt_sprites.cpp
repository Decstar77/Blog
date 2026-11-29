#include "gfx/rt_sprites.h"
#include "core/rt_assets.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>

using json = nlohmann::json;

/*
==========================
Load a pixel-art PNG from assets/ if present, otherwise return {0}
==========================
*/
static Texture2D try_load_asset_texture( const char * relPath ) {
    if ( !assets_file_exists( relPath ) ) {
        return {};
    }
    std::string fullPath = assets_path( relPath );
    Texture2D tex = LoadTexture( fullPath.c_str() );
    if ( tex.id != 0 ) {
        SetTextureFilter( tex, TEXTURE_FILTER_POINT );
    }
    return tex;
}

/*
==========================
Load a 16-tile PixelLab Wang tileset sheet + corner metadata JSON
==========================
*/
static bool load_wang_tileset( WangTileset & out, const char * sheetRelPath, const char * metaRelPath ) {
    out = {};
    if ( !assets_file_exists( sheetRelPath ) || !assets_file_exists( metaRelPath ) ) {
        return false;
    }

    try {
        std::ifstream ifs( assets_path( metaRelPath ) );
        if ( !ifs.is_open() ) {
            return false;
        }
        json j;
        ifs >> j;

        if ( !j.contains( "tileset_data" ) || !j["tileset_data"].contains( "tiles" ) ) {
            return false;
        }

        int loadedMaskCount = 0;
        for ( const auto & tile : j["tileset_data"]["tiles"] ) {
            if ( !tile.contains( "corners" ) || !tile.contains( "bounding_box" ) ) {
                continue;
            }
            const auto & c = tile["corners"];
            const auto & bb = tile["bounding_box"];
            int nw = ( c.value( "NW", "lower" ) == "upper" ) ? 1 : 0;
            int ne = ( c.value( "NE", "lower" ) == "upper" ) ? 1 : 0;
            int sw = ( c.value( "SW", "lower" ) == "upper" ) ? 1 : 0;
            int se = ( c.value( "SE", "lower" ) == "upper" ) ? 1 : 0;
            int mask = ( nw << 3 ) | ( ne << 2 ) | ( sw << 1 ) | se;

            out.rects[mask] = {
                (float) bb.value( "x", 0 ),
                (float) bb.value( "y", 0 ),
                (float) bb.value( "width", BUILD_TILE_PX ),
                (float) bb.value( "height", BUILD_TILE_PX )
            };
            loadedMaskCount++;
        }

        if ( loadedMaskCount < 16 ) {
            return false;
        }

        out.sheet = try_load_asset_texture( sheetRelPath );
        if ( out.sheet.id == 0 ) {
            return false;
        }
        out.loaded = true;
        return true;
    } catch ( ... ) {
        return false;
    }
}

/*
==========================
Map PixelLab direction name -> sim Entity::facing index (0=E,1=SE,2=S,3=SW,4=W,5=NW,6=N,7=NE)
==========================
*/
static int direction_name_to_facing( const std::string & dir ) {
    if ( dir == "east" )       return 0;
    if ( dir == "south-east" ) return 1;
    if ( dir == "south" )      return 2;
    if ( dir == "south-west" ) return 3;
    if ( dir == "west" )       return 4;
    if ( dir == "north-west" ) return 5;
    if ( dir == "north" )      return 6;
    if ( dir == "north-east" ) return 7;
    return -1;
}

/*
==========================
Recolor vivid red team-accent pixels on a unit sheet into team color for player p
==========================
*/
static Texture2D make_team_recolored_sheet( const Image & baseImg, uint8_t playerId ) {
    Image copy = ImageCopy( baseImg );
    if ( playerId != 0 ) {
        Color prim = team_color_primary( playerId );
        Color dark = team_color_dark( playerId );
        Color * pixels = LoadImageColors( copy );
        int total = copy.width * copy.height;
        for ( int i = 0; i < total; ++i ) {
            Color c = pixels[i];
            if ( c.a == 0 ) {
                continue;
            }
            if ( c.r >= 100 && (float) c.r > (float) c.g * 1.7f && (float) c.r > (float) c.b * 1.7f ) {
                float t = ( (float) c.r - 90.0f ) / 165.0f;
                t = std::clamp( t, 0.0f, 1.0f );
                Color outCol;
                outCol.r = (unsigned char) ( (float) dark.r + ( (float) prim.r - (float) dark.r ) * t );
                outCol.g = (unsigned char) ( (float) dark.g + ( (float) prim.g - (float) dark.g ) * t );
                outCol.b = (unsigned char) ( (float) dark.b + ( (float) prim.b - (float) dark.b ) * t );
                outCol.a = c.a;
                int x = i % copy.width;
                int y = i / copy.width;
                ImageDrawPixel( &copy, x, y, outCol );
            }
        }
        UnloadImageColors( pixels );
    }
    Texture2D tex = LoadTextureFromImage( copy );
    SetTextureFilter( tex, TEXTURE_FILTER_POINT );
    UnloadImage( copy );
    return tex;
}

/*
==========================
Load an 8-direction PixelLab character spritesheet + layout JSON
==========================
*/
static bool load_directional_unit_sheet( DirectionalSpriteSheet & out, const char * sheetRelPath, const char * metaRelPath ) {
    out = {};
    if ( !assets_file_exists( sheetRelPath ) || !assets_file_exists( metaRelPath ) ) {
        return false;
    }

    try {
        std::ifstream ifs( assets_path( metaRelPath ) );
        if ( !ifs.is_open() ) {
            return false;
        }
        json j;
        ifs >> j;

        const auto & ss = j["spritesheet"];
        out.frameW = ss["cell_size"].value( "width", 32 );
        out.frameH = ss["cell_size"].value( "height", 32 );

        // Default rect fallback
        for ( int f = 0; f < 8; ++f ) {
            out.dirRects[f] = { 0.0f, 0.0f, (float) out.frameW, (float) out.frameH };
        }

        if ( ss.contains( "rows" ) && ss["rows"].is_array() && !ss["rows"].empty() ) {
            const auto & row0 = ss["rows"][0];
            if ( row0.contains( "directions" ) && row0["directions"].is_array() ) {
                int col = 0;
                for ( const auto & dirVal : row0["directions"] ) {
                    int facing = direction_name_to_facing( dirVal.get<std::string>() );
                    if ( facing >= 0 && facing < 8 ) {
                        out.dirRects[facing] = {
                            (float) ( col * out.frameW ),
                            0.0f,
                            (float) out.frameW,
                            (float) out.frameH
                        };
                    }
                    col++;
                }
            }
        }

        Image baseImg = LoadImage( assets_path( sheetRelPath ).c_str() );
        if ( baseImg.data == nullptr ) {
            return false;
        }
        for ( uint8_t p = 0; p < MAX_PLAYERS; ++p ) {
            out.teamSheets[p] = make_team_recolored_sheet( baseImg, p );
        }
        UnloadImage( baseImg );
        out.loaded = true;
        return true;
    } catch ( ... ) {
        return false;
    }
}

/*
==========================
==========================
*/
Color team_color_primary( uint8_t playerId ) {
    switch ( playerId ) {
        case 0: return { 224, 56, 56, 255 };   // Crimson Red
        case 1: return { 56, 136, 240, 255 };  // Cobalt Blue
        case 2: return { 40, 200, 152, 255 };  // Teal
        case 3: return { 232, 168, 40, 255 };  // Amber
        default: return { 180, 180, 180, 255 };
    }
}

/*
==========================
==========================
*/
Color team_color_dark( uint8_t playerId ) {
    switch ( playerId ) {
        case 0: return { 140, 28, 28, 255 };
        case 1: return { 28, 74, 156, 255 };
        case 2: return { 20, 118, 88, 255 };
        case 3: return { 146, 98, 16, 255 };
        default: return { 96, 96, 96, 255 };
    }
}

/*
==========================
==========================
*/
static Texture2D upload_pixel_texture( Image img ) {
    Texture2D tex = LoadTextureFromImage( img );
    SetTextureFilter( tex, TEXTURE_FILTER_POINT );
    UnloadImage( img );
    return tex;
}

static inline uint32_t tile_hash( uint32_t x, uint32_t y, uint32_t seed ) {
    uint32_t h = x * 374761393u + y * 668265263u + seed * 1442695041u;
    h = ( h ^ ( h >> 13 ) ) * 1274126177u;
    return h ^ ( h >> 16 );
}

/*
==========================
Terrain 32x32 tiles
==========================
*/
static Texture2D make_grass_tile( int variant ) {
    Image img = GenImageColor( 32, 32, { 54, 78, 44, 255 } );
    for ( int y = 0; y < 32; ++y ) {
        for ( int x = 0; x < 32; ++x ) {
            uint32_t h = tile_hash( (uint32_t) x, (uint32_t) y, (uint32_t) ( variant + 10 ) );
            uint32_t r = h & 31u;
            if ( r < 5 ) {
                ImageDrawPixel( &img, x, y, { 64, 92, 50, 255 } );
            } else if ( r < 10 ) {
                ImageDrawPixel( &img, x, y, { 46, 68, 38, 255 } );
            } else if ( r == 11 ) {
                ImageDrawPixel( &img, x, y, { 78, 106, 56, 255 } );
            }
        }
    }
    return upload_pixel_texture( img );
}

static Texture2D make_stone_tile( int variant ) {
    Image img = GenImageColor( 32, 32, { 92, 102, 114, 255 } );
    for ( int y = 0; y < 32; ++y ) {
        for ( int x = 0; x < 32; ++x ) {
            uint32_t h = tile_hash( (uint32_t) x, (uint32_t) y, (uint32_t) ( variant + 30 ) );
            uint32_t r = h & 31u;
            if ( r < 6 ) {
                ImageDrawPixel( &img, x, y, { 112, 122, 136, 255 } );
            } else if ( r < 12 ) {
                ImageDrawPixel( &img, x, y, { 72, 80, 92, 255 } );
            }
        }
    }
    return upload_pixel_texture( img );
}

static Texture2D make_dirt_tile( int variant ) {
    Image img = GenImageColor( 32, 32, { 104, 88, 62, 255 } );
    for ( int y = 0; y < 32; ++y ) {
        for ( int x = 0; x < 32; ++x ) {
            uint32_t h = tile_hash( (uint32_t) x, (uint32_t) y, (uint32_t) ( variant + 50 ) );
            uint32_t r = h & 31u;
            if ( r < 6 ) {
                ImageDrawPixel( &img, x, y, { 118, 100, 72, 255 } );
            } else if ( r < 12 ) {
                ImageDrawPixel( &img, x, y, { 88, 74, 52, 255 } );
            } else if ( r == 13 ) {
                ImageDrawPixel( &img, x, y, { 132, 114, 84, 255 } );
            }
        }
    }
    return upload_pixel_texture( img );
}

static Texture2D make_metal_tile( int variant ) {
    Image img = GenImageColor( 32, 32, { 72, 78, 86, 255 } );
    ImageDrawRectangleLines( &img, { 0, 0, 32, 32 }, 1, { 52, 58, 66, 255 } );
    ImageDrawRectangleLines( &img, { 1, 1, 30, 30 }, 1, { 86, 94, 104, 255 } );
    // Corner rivets
    ImageDrawPixel( &img, 3, 3, { 44, 48, 54, 255 } );
    ImageDrawPixel( &img, 28, 3, { 44, 48, 54, 255 } );
    ImageDrawPixel( &img, 3, 28, { 44, 48, 54, 255 } );
    ImageDrawPixel( &img, 28, 28, { 44, 48, 54, 255 } );
    if ( variant == 0 ) {
        ImageDrawLine( &img, 4, 16, 27, 16, { 60, 66, 74, 255 } );
    }
    return upload_pixel_texture( img );
}

static Texture2D make_cliff_tile( int variant ) {
    // 2.5D beveled rocky plateau / choke ridge
    Image img = GenImageColor( 32, 32, { 52, 48, 44, 255 } );
    // Top face
    ImageDrawRectangle( &img, 1, 1, 30, 21, { 82, 74, 66, 255 } );
    ImageDrawRectangle( &img, 2, 2, 28, 18, { 96, 86, 76, 255 } );
    // Bevel highlight top-left
    ImageDrawLine( &img, 1, 1, 30, 1, { 126, 114, 100, 255 } );
    ImageDrawLine( &img, 1, 1, 1, 21, { 114, 102, 90, 255 } );
    // Steep dark cliff south face
    ImageDrawRectangle( &img, 1, 22, 30, 9, { 46, 40, 36, 255 } );
    ImageDrawLine( &img, 1, 22, 30, 22, { 34, 30, 28, 255 } );
    // Rock fissures
    for ( int x = 4; x < 28; x += 6 ) {
        int off = (int) ( tile_hash( (uint32_t) x, (uint32_t) variant, 99u ) & 3u );
        ImageDrawLine( &img, x + off, 23, x + off - 1, 30, { 32, 28, 24, 255 } );
        ImageDrawPixel( &img, x + 2, 6 + off * 3, { 72, 64, 58, 255 } );
    }
    return upload_pixel_texture( img );
}

/*
==========================
Resources: Mineral Patches (64x32) & Vespene Geyser (128x64)
==========================
*/
static Texture2D make_mineral_sprite( int stage ) {
    Image img = GenImageColor( 64, 32, BLANK );
    // Ground shadow
    ImageDrawCircle( &img, 32, 22, 16, { 18, 26, 34, 140 } );
    ImageDrawCircle( &img, 20, 22, 11, { 18, 26, 34, 140 } );
    ImageDrawCircle( &img, 44, 22, 11, { 18, 26, 34, 140 } );

    int spireCount = ( stage == 0 ) ? 5 : ( stage == 1 ? 3 : 2 );
    const int sx[5] = { 16, 26, 36, 46, 31 };
    const int sh[5] = { 14, 20, 18, 13, 24 };

    for ( int i = 0; i < spireCount; ++i ) {
        int cx = sx[i];
        int h = sh[i];
        int baseY = 26;
        for ( int y = 0; y < h; ++y ) {
            int halfW = ( ( h - y ) * 5 ) / h + 2;
            if ( y < 4 ) {
                halfW = y + 1;
            }
            for ( int x = -halfW; x <= halfW; ++x ) {
                Color col = { 54, 184, 242, 255 };
                if ( x < -1 ) {
                    col = { 132, 232, 255, 255 }; // sunlit facet
                } else if ( x > 1 ) {
                    col = { 26, 118, 184, 255 };  // shaded facet
                }
                if ( y < 3 ) {
                    col = { 210, 250, 255, 255 }; // crystal tip
                }
                ImageDrawPixel( &img, cx + x, baseY - h + y, col );
            }
        }
    }
    return upload_pixel_texture( img );
}

static void image_draw_ellipse( Image & img, int cx, int cy, int rx, int ry, Color col ) {
    for ( int dy = -ry; dy <= ry; ++dy ) {
        for ( int dx = -rx; dx <= rx; ++dx ) {
            int64_t lhs = (int64_t) dx * dx * (int64_t) ry * ry + (int64_t) dy * dy * (int64_t) rx * rx;
            int64_t rhs = (int64_t) rx * rx * (int64_t) ry * ry;
            if ( lhs <= rhs ) {
                ImageDrawPixel( &img, cx + dx, cy + dy, col );
            }
        }
    }
}

static Texture2D make_geyser_sprite() {
    Image img = GenImageColor( 128, 64, BLANK );
    // Outer rocky mound
    image_draw_ellipse( img, 64, 34, 54, 22, { 68, 64, 58, 255 } );
    image_draw_ellipse( img, 64, 32, 46, 18, { 88, 82, 72, 255 } );
    // Dark inner crater
    image_draw_ellipse( img, 64, 32, 32, 12, { 30, 34, 28, 255 } );
    // Glowing green vespene pool
    image_draw_ellipse( img, 64, 32, 22, 8, { 44, 186, 76, 255 } );
    image_draw_ellipse( img, 64, 32, 14, 4, { 112, 244, 122, 255 } );
    ImageDrawRectangle( &img, 56, 31, 14, 3, { 196, 255, 190, 255 } );
    return upload_pixel_texture( img );
}

/*
==========================
Unit sprites (pixel art)
==========================
*/
static Texture2D make_worker_sprite( Color team, Color teamDark ) {
    Image img = GenImageColor( 16, 16, BLANK );
    // Yellow-steel industrial chassis
    ImageDrawRectangle( &img, 4, 4, 8, 9, { 188, 160, 74, 255 } );
    ImageDrawRectangle( &img, 5, 5, 6, 7, { 216, 188, 96, 255 } );
    // Team shoulders
    ImageDrawRectangle( &img, 2, 5, 3, 6, team );
    ImageDrawRectangle( &img, 11, 5, 3, 6, team );
    ImageDrawPixel( &img, 2, 10, teamDark );
    ImageDrawPixel( &img, 13, 10, teamDark );
    // Cockpit visor
    ImageDrawRectangle( &img, 6, 6, 4, 3, { 70, 192, 232, 255 } );
    ImageDrawPixel( &img, 6, 6, { 180, 242, 255, 255 } );
    // Front clamp arms
    ImageDrawRectangle( &img, 3, 11, 2, 3, { 120, 128, 138, 255 } );
    ImageDrawRectangle( &img, 11, 11, 2, 3, { 120, 128, 138, 255 } );
    // Outline shadow pixels
    ImageDrawRectangleLines( &img, { 4, 4, 8, 9 }, 1, { 34, 36, 42, 255 } );
    return upload_pixel_texture( img );
}

static Texture2D make_marine_sprite( Color team, Color teamDark ) {
    Image img = GenImageColor( 16, 16, BLANK );
    // Legs
    ImageDrawRectangle( &img, 5, 11, 2, 4, { 68, 76, 88, 255 } );
    ImageDrawRectangle( &img, 9, 11, 2, 4, { 68, 76, 88, 255 } );
    // Bulky torso armor
    ImageDrawRectangle( &img, 4, 5, 8, 7, { 128, 138, 152, 255 } );
    // Team pauldrons
    ImageDrawRectangle( &img, 2, 5, 3, 5, team );
    ImageDrawRectangle( &img, 11, 5, 3, 5, team );
    ImageDrawRectangle( &img, 2, 9, 3, 1, teamDark );
    ImageDrawRectangle( &img, 11, 9, 3, 1, teamDark );
    // Helmet & visor
    ImageDrawRectangle( &img, 5, 2, 6, 4, { 156, 168, 182, 255 } );
    ImageDrawRectangle( &img, 6, 4, 4, 2, { 46, 56, 70, 255 } );
    ImageDrawPixel( &img, 7, 4, { 240, 210, 88, 255 } );
    // Rifle across front
    ImageDrawRectangle( &img, 7, 8, 7, 2, { 46, 50, 58, 255 } );
    ImageDrawPixel( &img, 14, 8, { 180, 190, 200, 255 } );
    return upload_pixel_texture( img );
}

static Texture2D make_tank_sprite( Color team, Color teamDark ) {
    Image img = GenImageColor( 28, 28, BLANK );
    // Heavy treads left & right
    ImageDrawRectangle( &img, 3, 4, 5, 20, { 44, 48, 54, 255 } );
    ImageDrawRectangle( &img, 20, 4, 5, 20, { 44, 48, 54, 255 } );
    for ( int y = 5; y < 23; y += 3 ) {
        ImageDrawLine( &img, 3, y, 7, y, { 78, 84, 92, 255 } );
        ImageDrawLine( &img, 20, y, 24, y, { 78, 84, 92, 255 } );
    }
    // Armored hull
    ImageDrawRectangle( &img, 7, 5, 14, 18, { 116, 126, 138, 255 } );
    ImageDrawRectangleLines( &img, { 7, 5, 14, 18 }, 1, { 46, 52, 60, 255 } );
    // Team trim stripes on hull
    ImageDrawRectangle( &img, 8, 6, 12, 3, team );
    ImageDrawRectangle( &img, 8, 19, 12, 3, teamDark );
    // Turret
    ImageDrawRectangle( &img, 9, 9, 10, 10, { 148, 158, 170, 255 } );
    ImageDrawRectangleLines( &img, { 9, 9, 10, 10 }, 1, { 52, 58, 66, 255 } );
    ImageDrawRectangle( &img, 11, 11, 6, 6, team );
    ImageDrawRectangle( &img, 12, 12, 4, 4, { 180, 192, 206, 255 } );
    return upload_pixel_texture( img );
}

/*
==========================
Building sprites (2.5D oblique top-down pixel art)
==========================
*/
static void draw_building_base( Image & img, int w, int h, Color roof, Color wall, Color team, Color teamDark ) {
    // Ground drop margin
    ImageDrawRectangle( &img, 4, 6, w - 8, h - 10, { 26, 28, 34, 220 } );
    // Main 2.5D south wall face
    int roofH = ( h * 68 ) / 100;
    ImageDrawRectangle( &img, 6, roofH, w - 12, h - roofH - 6, wall );
    // Roof slab
    ImageDrawRectangle( &img, 6, 6, w - 12, roofH - 4, roof );
    // Top bevel highlight
    ImageDrawLine( &img, 6, 6, w - 7, 6, { 176, 186, 198, 255 } );
    ImageDrawLine( &img, 6, 6, 6, roofH + 2, { 146, 156, 168, 255 } );
    // Outer outline
    ImageDrawRectangleLines( &img, { 6, 6, (float) ( w - 12 ), (float) ( h - 12 ) }, 1, { 32, 36, 42, 255 } );
    // Team stripes on roof corners
    ImageDrawRectangle( &img, 10, 10, 14, 5, team );
    ImageDrawRectangle( &img, w - 24, 10, 14, 5, team );
    ImageDrawRectangle( &img, 10, roofH + 4, w - 20, 4, teamDark );
}

static Texture2D make_command_center_sprite( Color team, Color teamDark ) {
    const int w = 128, h = 96;
    Image img = GenImageColor( w, h, BLANK );
    draw_building_base( img, w, h, { 118, 126, 138, 255 }, { 64, 70, 80, 255 }, team, teamDark );
    // Central octagonal command deck
    ImageDrawRectangle( &img, 26, 16, 76, 44, { 92, 100, 112, 255 } );
    ImageDrawRectangleLines( &img, { 26, 16, 76, 44 }, 2, { 50, 56, 66, 255 } );
    // Glowing command bridge dome
    ImageDrawCircle( &img, 64, 38, 15, { 44, 52, 64, 255 } );
    ImageDrawCircle( &img, 64, 38, 12, team );
    ImageDrawCircle( &img, 64, 38, 7, { 72, 198, 242, 255 } );
    ImageDrawCircle( &img, 61, 35, 3, { 188, 244, 255, 255 } );
    // Front docking bay door
    ImageDrawRectangle( &img, 46, 68, 36, 18, { 34, 38, 46, 255 } );
    ImageDrawRectangle( &img, 50, 72, 28, 12, { 232, 186, 64, 255 } );
    ImageDrawRectangle( &img, 54, 74, 20, 10, { 42, 46, 54, 255 } );
    return upload_pixel_texture( img );
}

static Texture2D make_supply_depot_sprite( Color team, Color teamDark ) {
    const int w = 96, h = 64;
    Image img = GenImageColor( w, h, BLANK );
    draw_building_base( img, w, h, { 110, 118, 128, 255 }, { 62, 68, 78, 255 }, team, teamDark );
    // Twin armored storage pods
    ImageDrawRectangle( &img, 14, 16, 30, 24, { 142, 152, 164, 255 } );
    ImageDrawRectangleLines( &img, { 14, 16, 30, 24 }, 1, { 48, 54, 62, 255 } );
    ImageDrawRectangle( &img, 52, 16, 30, 24, { 142, 152, 164, 255 } );
    ImageDrawRectangleLines( &img, { 52, 16, 30, 24 }, 1, { 48, 54, 62, 255 } );
    // Glowing amber status vents
    ImageDrawRectangle( &img, 20, 24, 18, 6, { 226, 174, 58, 255 } );
    ImageDrawRectangle( &img, 58, 24, 18, 6, { 226, 174, 58, 255 } );
    return upload_pixel_texture( img );
}

static Texture2D make_refinery_sprite( Color team, Color teamDark ) {
    const int w = 128, h = 64;
    Image img = GenImageColor( w, h, BLANK );
    draw_building_base( img, w, h, { 98, 108, 116, 255 }, { 56, 62, 68, 255 }, team, teamDark );
    // Green glowing vespene tanks
    ImageDrawRectangle( &img, 18, 16, 26, 24, { 38, 154, 72, 255 } );
    ImageDrawRectangle( &img, 22, 19, 10, 18, { 104, 236, 126, 255 } );
    ImageDrawRectangleLines( &img, { 18, 16, 26, 24 }, 1, { 30, 42, 34, 255 } );
    // Central extractor rig & pipes
    ImageDrawRectangle( &img, 52, 12, 24, 30, { 134, 144, 154, 255 } );
    ImageDrawCircle( &img, 64, 26, 8, { 44, 52, 58, 255 } );
    ImageDrawCircle( &img, 64, 26, 4, { 96, 234, 116, 255 } );
    ImageDrawRectangle( &img, 84, 16, 26, 24, { 38, 154, 72, 255 } );
    ImageDrawRectangle( &img, 88, 19, 10, 18, { 104, 236, 126, 255 } );
    return upload_pixel_texture( img );
}

static Texture2D make_barracks_sprite( Color team, Color teamDark ) {
    const int w = 128, h = 96;
    Image img = GenImageColor( w, h, BLANK );
    draw_building_base( img, w, h, { 106, 114, 126, 255 }, { 58, 64, 74, 255 }, team, teamDark );
    // Armored roof wings & vents
    ImageDrawRectangle( &img, 14, 20, 42, 34, { 132, 142, 154, 255 } );
    ImageDrawRectangle( &img, 72, 20, 42, 34, { 132, 142, 154, 255 } );
    ImageDrawRectangle( &img, 20, 26, 30, 8, team );
    ImageDrawRectangle( &img, 78, 26, 30, 8, team );
    // Central garrison gate
    ImageDrawRectangle( &img, 48, 64, 32, 22, { 32, 36, 44, 255 } );
    ImageDrawRectangle( &img, 52, 68, 24, 16, { 76, 170, 212, 255 } );
    return upload_pixel_texture( img );
}

static Texture2D make_factory_sprite( Color team, Color teamDark ) {
    const int w = 128, h = 96;
    Image img = GenImageColor( w, h, BLANK );
    draw_building_base( img, w, h, { 104, 106, 114, 255 }, { 58, 58, 66, 255 }, team, teamDark );
    // Twin industrial smokestacks
    ImageDrawCircle( &img, 28, 28, 10, { 54, 58, 64, 255 } );
    ImageDrawCircle( &img, 28, 28, 6, { 26, 28, 32, 255 } );
    ImageDrawCircle( &img, 28, 50, 10, { 54, 58, 64, 255 } );
    ImageDrawCircle( &img, 28, 50, 6, { 26, 28, 32, 255 } );
    // Heavy vehicle assembly deck + hazard stripes
    ImageDrawRectangle( &img, 50, 18, 64, 40, { 84, 88, 98, 255 } );
    ImageDrawRectangleLines( &img, { 50, 18, 64, 40 }, 2, { 42, 46, 52, 255 } );
    for ( int x = 54; x < 110; x += 8 ) {
        ImageDrawRectangle( &img, x, 50, 4, 5, { 228, 178, 48, 255 } );
    }
    ImageDrawRectangle( &img, 56, 24, 52, 20, team );
    ImageDrawRectangle( &img, 62, 28, 40, 12, { 142, 148, 160, 255 } );
    // Front vehicle ramp
    ImageDrawRectangle( &img, 56, 66, 48, 20, { 34, 38, 44, 255 } );
    return upload_pixel_texture( img );
}

static Texture2D make_scaffold_tile() {
    Image img = GenImageColor( 32, 32, { 180, 148, 58, 70 } );
    ImageDrawRectangleLines( &img, { 0, 0, 32, 32 }, 2, { 216, 174, 62, 220 } );
    ImageDrawLine( &img, 0, 0, 31, 31, { 216, 174, 62, 180 } );
    ImageDrawLine( &img, 31, 0, 0, 31, { 216, 174, 62, 180 } );
    return upload_pixel_texture( img );
}

/*
==========================
==========================
*/
void sprites_init( SpriteBank & bank ) {
    bank = {};
    char pathBuf[128];

    // Load PixelLab 16-tile Grass <-> Stone Wang autotileset
    load_wang_tileset( bank.grassStoneWang, "sprites/terrain/grass_stone_sheet.png", "sprites/terrain/grass_stone_metadata.json" );

    for ( int i = 0; i < 4; ++i ) {
        snprintf( pathBuf, sizeof( pathBuf ), "sprites/terrain/grass_%d.png", i );
        bank.terrainGrass[i] = try_load_asset_texture( pathBuf );
        if ( bank.terrainGrass[i].id == 0 ) bank.terrainGrass[i] = make_grass_tile( i );

        snprintf( pathBuf, sizeof( pathBuf ), "sprites/terrain/stone_%d.png", i );
        bank.terrainStone[i] = try_load_asset_texture( pathBuf );
        if ( bank.terrainStone[i].id == 0 ) bank.terrainStone[i] = make_stone_tile( i );

        snprintf( pathBuf, sizeof( pathBuf ), "sprites/terrain/dirt_%d.png", i );
        bank.terrainDirt[i] = try_load_asset_texture( pathBuf );
        if ( bank.terrainDirt[i].id == 0 ) bank.terrainDirt[i] = make_dirt_tile( i );

        snprintf( pathBuf, sizeof( pathBuf ), "sprites/terrain/metal_%d.png", i );
        bank.terrainMetal[i] = try_load_asset_texture( pathBuf );
        if ( bank.terrainMetal[i].id == 0 ) bank.terrainMetal[i] = make_metal_tile( i );

        snprintf( pathBuf, sizeof( pathBuf ), "sprites/terrain/cliff_%d.png", i );
        bank.terrainCliff[i] = try_load_asset_texture( pathBuf );
        if ( bank.terrainCliff[i].id == 0 ) bank.terrainCliff[i] = make_cliff_tile( i );
    }

    for ( int s = 0; s < 3; ++s ) {
        snprintf( pathBuf, sizeof( pathBuf ), "sprites/resources/mineral_%d.png", s );
        bank.mineral[s] = try_load_asset_texture( pathBuf );
        if ( bank.mineral[s].id == 0 ) bank.mineral[s] = make_mineral_sprite( s );
    }

    bank.geyser = try_load_asset_texture( "sprites/resources/geyser.png" );
    if ( bank.geyser.id == 0 ) bank.geyser = make_geyser_sprite();

    bank.scaffoldTile = try_load_asset_texture( "sprites/buildings/scaffold.png" );
    if ( bank.scaffoldTile.id == 0 ) bank.scaffoldTile = make_scaffold_tile();

    // Load PixelLab 8-direction unit sheets (with per-player team color recoloring)
    load_directional_unit_sheet(
        bank.unitSheets[Entity_Marine],
        "sprites/units/marine/Terran_Marine-Idle.png",
        "sprites/units/marine/Terran_Marine-Idle.json"
    );

    for ( uint8_t p = 0; p < MAX_PLAYERS; ++p ) {
        Color prim = team_color_primary( p );
        Color dark = team_color_dark( p );
        bank.entitySprites[p][Entity_Worker] = make_worker_sprite( prim, dark );
        bank.entitySprites[p][Entity_Marine] = make_marine_sprite( prim, dark );
        bank.entitySprites[p][Entity_Tank] = make_tank_sprite( prim, dark );
        bank.entitySprites[p][Entity_CommandCenter] = make_command_center_sprite( prim, dark );
        bank.entitySprites[p][Entity_SupplyDepot] = make_supply_depot_sprite( prim, dark );
        bank.entitySprites[p][Entity_Refinery] = make_refinery_sprite( prim, dark );
        bank.entitySprites[p][Entity_Barracks] = make_barracks_sprite( prim, dark );
        bank.entitySprites[p][Entity_Factory] = make_factory_sprite( prim, dark );
    }
}

/*
==========================
==========================
*/
void sprites_shutdown( SpriteBank & bank ) {
    if ( bank.grassStoneWang.loaded && bank.grassStoneWang.sheet.id != 0 ) {
        UnloadTexture( bank.grassStoneWang.sheet );
    }
    for ( int i = 0; i < 4; ++i ) {
        UnloadTexture( bank.terrainGrass[i] );
        UnloadTexture( bank.terrainStone[i] );
        UnloadTexture( bank.terrainDirt[i] );
        UnloadTexture( bank.terrainMetal[i] );
        UnloadTexture( bank.terrainCliff[i] );
    }
    for ( int s = 0; s < 3; ++s ) {
        UnloadTexture( bank.mineral[s] );
    }
    UnloadTexture( bank.geyser );
    UnloadTexture( bank.scaffoldTile );

    for ( int k = 1; k < Entity_KindCount; ++k ) {
        if ( bank.unitSheets[k].loaded ) {
            for ( uint8_t p = 0; p < MAX_PLAYERS; ++p ) {
                if ( bank.unitSheets[k].teamSheets[p].id != 0 ) {
                    UnloadTexture( bank.unitSheets[k].teamSheets[p] );
                }
            }
        }
    }

    for ( uint8_t p = 0; p < MAX_PLAYERS; ++p ) {
        for ( int k = 1; k < Entity_KindCount; ++k ) {
            if ( bank.entitySprites[p][k].id != 0 ) {
                UnloadTexture( bank.entitySprites[p][k] );
            }
        }
    }
}
