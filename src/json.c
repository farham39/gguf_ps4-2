#include "json.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#define JSON_MAX_DEPTH 64

typedef struct {
    const char *s;
    size_t      len;
    size_t      i;
    int         err;
} jparser;

static json_value *jnew(json_type t)
{
    json_value *v = (json_value *)calloc(1, sizeof(json_value));
    if (v) v->type = t;
    return v;
}

static void jskip_ws(jparser *p)
{
    while (p->i < p->len) {
        char c = p->s[p->i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p->i++;
        else break;
    }
}

static int jhexval(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int jput(char **buf, size_t *n, size_t *cap, char c)
{
    if (*n + 2 > *cap) {
        size_t nc = *cap ? *cap * 2 : 64;
        char *nb = (char *)realloc(*buf, nc);
        if (!nb) return -1;
        *buf = nb;
        *cap = nc;
    }
    (*buf)[(*n)++] = c;
    return 0;
}

static char *jparse_string(jparser *p)
{
    /* p->s[p->i] == '"' */
    p->i++;
    size_t cap = 32, n = 0;
    char *out = (char *)malloc(cap);
    if (!out) { p->err = 1; return NULL; }

    while (p->i < p->len) {
        unsigned char c = (unsigned char)p->s[p->i++];
        if (c == '"') { out[n] = '\0'; return out; }

        if (c != '\\') {
            if (jput(&out, &n, &cap, (char)c) != 0) break;
            continue;
        }

        if (p->i >= p->len) break;
        char e = p->s[p->i++];
        char ch;
        switch (e) {
        case '"':  ch = '"';  break;
        case '\\': ch = '\\'; break;
        case '/':  ch = '/';  break;
        case 'b':  ch = '\b'; break;
        case 'f':  ch = '\f'; break;
        case 'n':  ch = '\n'; break;
        case 'r':  ch = '\r'; break;
        case 't':  ch = '\t'; break;
        case 'u': {
            if (p->i + 4 > p->len) goto fail;
            unsigned cp = 0;
            for (int k = 0; k < 4; k++) {
                int h = jhexval(p->s[p->i + k]);
                if (h < 0) goto fail;
                cp = cp * 16u + (unsigned)h;
            }
            p->i += 4;
            if (cp >= 0xD800 && cp <= 0xDBFF && p->i + 6 <= p->len &&
                p->s[p->i] == '\\' && p->s[p->i + 1] == 'u') {
                unsigned lo = 0;
                int ok = 1;
                for (int k = 0; k < 4; k++) {
                    int h = jhexval(p->s[p->i + 2 + k]);
                    if (h < 0) { ok = 0; break; }
                    lo = lo * 16u + (unsigned)h;
                }
                if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                    p->i += 6;
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                }
            }
            unsigned char tmp[4];
            int tl;
            if (cp < 0x80) {
                tmp[0] = (unsigned char)cp; tl = 1;
            } else if (cp < 0x800) {
                tmp[0] = (unsigned char)(0xC0 | (cp >> 6));
                tmp[1] = (unsigned char)(0x80 | (cp & 0x3F));
                tl = 2;
            } else if (cp < 0x10000) {
                tmp[0] = (unsigned char)(0xE0 | (cp >> 12));
                tmp[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
                tmp[2] = (unsigned char)(0x80 | (cp & 0x3F));
                tl = 3;
            } else {
                tmp[0] = (unsigned char)(0xF0 | (cp >> 18));
                tmp[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
                tmp[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
                tmp[3] = (unsigned char)(0x80 | (cp & 0x3F));
                tl = 4;
            }
            for (int k = 0; k < tl; k++)
                if (jput(&out, &n, &cap, (char)tmp[k]) != 0) goto fail;
            continue;
        }
        default:
            goto fail;
        }
        if (jput(&out, &n, &cap, ch) != 0) goto fail;
    }

fail:
    free(out);
    p->err = 1;
    return NULL;
}

static json_value *jparse_value(jparser *p, int depth);

static int jarr_push(json_value *v, char *key, json_value *item)
{
    int n = v->count;
    json_value **ni = (json_value **)realloc(v->items, sizeof(json_value *) * (size_t)(n + 1));
    if (!ni) return -1;
    v->items = ni;
    if (v->type == JSON_OBJ) {
        char **nk = (char **)realloc(v->keys, sizeof(char *) * (size_t)(n + 1));
        if (!nk) return -1;
        v->keys = nk;
        v->keys[n] = key;
    }
    v->items[n] = item;
    v->count = n + 1;
    return 0;
}

static json_value *jparse_object(jparser *p, int depth)
{
    json_value *obj = jnew(JSON_OBJ);
    if (!obj) { p->err = 1; return NULL; }
    p->i++; /* '{' */
    jskip_ws(p);
    if (p->i < p->len && p->s[p->i] == '}') { p->i++; return obj; }

    for (;;) {
        jskip_ws(p);
        if (p->i >= p->len || p->s[p->i] != '"') goto fail;
        char *key = jparse_string(p);
        if (!key) goto fail;
        jskip_ws(p);
        if (p->i >= p->len || p->s[p->i] != ':') { free(key); goto fail; }
        p->i++;
        json_value *val = jparse_value(p, depth + 1);
        if (!val) { free(key); goto fail; }
        if (jarr_push(obj, key, val) != 0) { free(key); json_free(val); goto fail; }
        jskip_ws(p);
        if (p->i >= p->len) goto fail;
        if (p->s[p->i] == ',') { p->i++; continue; }
        if (p->s[p->i] == '}') { p->i++; return obj; }
        goto fail;
    }
fail:
    json_free(obj);
    p->err = 1;
    return NULL;
}

static json_value *jparse_array(jparser *p, int depth)
{
    json_value *arr = jnew(JSON_ARR);
    if (!arr) { p->err = 1; return NULL; }
    p->i++; /* '[' */
    jskip_ws(p);
    if (p->i < p->len && p->s[p->i] == ']') { p->i++; return arr; }

    for (;;) {
        json_value *val = jparse_value(p, depth + 1);
        if (!val) goto fail;
        if (jarr_push(arr, NULL, val) != 0) { json_free(val); goto fail; }
        jskip_ws(p);
        if (p->i >= p->len) goto fail;
        if (p->s[p->i] == ',') { p->i++; continue; }
        if (p->s[p->i] == ']') { p->i++; return arr; }
        goto fail;
    }
fail:
    json_free(arr);
    p->err = 1;
    return NULL;
}

static json_value *jparse_value(jparser *p, int depth)
{
    if (depth > JSON_MAX_DEPTH) { p->err = 1; return NULL; }
    jskip_ws(p);
    if (p->i >= p->len) { p->err = 1; return NULL; }

    char c = p->s[p->i];
    if (c == '{') return jparse_object(p, depth);
    if (c == '[') return jparse_array(p, depth);
    if (c == '"') {
        char *s = jparse_string(p);
        if (!s) return NULL;
        json_value *v = jnew(JSON_STR);
        if (!v) { free(s); p->err = 1; return NULL; }
        v->str = s;
        return v;
    }
    if (c == 't' && p->len - p->i >= 4 && memcmp(p->s + p->i, "true", 4) == 0) {
        p->i += 4;
        json_value *v = jnew(JSON_BOOL);
        if (v) v->boolean = 1;
        return v;
    }
    if (c == 'f' && p->len - p->i >= 5 && memcmp(p->s + p->i, "false", 5) == 0) {
        p->i += 5;
        return jnew(JSON_BOOL);
    }
    if (c == 'n' && p->len - p->i >= 4 && memcmp(p->s + p->i, "null", 4) == 0) {
        p->i += 4;
        return jnew(JSON_NULL);
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        size_t start = p->i;
        while (p->i < p->len) {
            char d = p->s[p->i];
            if ((d >= '0' && d <= '9') || d == '-' || d == '+' || d == '.' ||
                d == 'e' || d == 'E') p->i++;
            else break;
        }
        size_t n = p->i - start;
        char tmp[64];
        if (n >= sizeof(tmp)) n = sizeof(tmp) - 1;
        memcpy(tmp, p->s + start, n);
        tmp[n] = '\0';
        json_value *v = jnew(JSON_NUM);
        if (v) v->num = strtod(tmp, NULL);
        return v;
    }

    p->err = 1;
    return NULL;
}

json_value *json_parse(const char *text, size_t len)
{
    if (!text) return NULL;
    jparser p;
    p.s = text;
    p.len = len;
    p.i = 0;
    p.err = 0;
    json_value *v = jparse_value(&p, 0);
    if (p.err) { json_free(v); return NULL; }
    return v;
}

void json_free(json_value *v)
{
    if (!v) return;
    if (v->str) free(v->str);
    for (int i = 0; i < v->count; i++) {
        if (v->keys) free(v->keys[i]);
        if (v->items) json_free(v->items[i]);
    }
    free(v->keys);
    free(v->items);
    free(v);
}

json_value *json_get(const json_value *obj, const char *key)
{
    if (!obj || obj->type != JSON_OBJ || !key) return NULL;
    for (int i = 0; i < obj->count; i++) {
        if (obj->keys && obj->keys[i] && strcmp(obj->keys[i], key) == 0)
            return obj->items[i];
    }
    return NULL;
}

int json_is_type(const json_value *v, json_type t) { return v && v->type == t; }

const char *json_string(const json_value *v, const char *def)
{
    if (!v) return def;
    if (v->type == JSON_STR) return v->str;
    return def;
}

double json_number(const json_value *v, double def)
{
    if (!v) return def;
    if (v->type == JSON_NUM) return v->num;
    if (v->type == JSON_BOOL) return v->boolean ? 1.0 : 0.0;
    return def;
}

int json_boolval(const json_value *v, int def)
{
    if (!v) return def;
    if (v->type == JSON_BOOL) return v->boolean;
    if (v->type == JSON_NUM) return v->num != 0.0;
    return def;
}
