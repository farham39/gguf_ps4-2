/* assets.h - web UI files embedded into the binary at build time */
#ifndef PS4LLM_ASSETS_H
#define PS4LLM_ASSETS_H

typedef struct {
    const char          *path;
    const char          *ctype;
    const unsigned char *data;
    unsigned int         len;
} web_asset;

extern const web_asset web_assets[];
extern const int       web_assets_count;

#endif
