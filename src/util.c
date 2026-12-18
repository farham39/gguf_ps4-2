#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <ctype.h>
#include <sys/stat.h>
#include <sys/types.h>

#ifdef _WIN32
#  include <direct.h>
#  include <windows.h>
#  define MKDIR(p) _mkdir(p)
#else
#  include <time.h>
#  define MKDIR(p) mkdir(p, 0777)
#endif

/* ------------------------------------------------------------------ sbuf */

void sb_init(sbuf *s) { s->buf = NULL; s->len = 0; s->cap = 0; }

void sb_free(sbuf *s) { free(s->buf); sb_init(s); }

void sb_clear(sbuf *s) { s->len = 0; if (s->buf) s->buf[0] = '\0'; }

void sb_reserve(sbuf *s, size_t need)
{
    size_t want = s->len + need + 1;
    if (want <= s->cap) return;
    size_t cap = s->cap ? s->cap : 256;
    while (cap < want) cap *= 2;
    char *nb = (char *)realloc(s->buf, cap);
    if (!nb) return;            /* OOM: keep old buffer, caller keeps going */
    s->buf = nb;
    s->cap = cap;
    if (s->len == 0) s->buf[0] = '\0';
}

void sb_add(sbuf *s, const char *data, size_t n)
{
    if (!data || n == 0) return;
    sb_reserve(s, n);
    if (!s->buf) return;
    memcpy(s->buf + s->len, data, n);
    s->len += n;
    s->buf[s->len] = '\0';
}

void sb_puts(sbuf *s, const char *str) { if (str) sb_add(s, str, strlen(str)); }

void sb_putc(sbuf *s, char c) { sb_add(s, &c, 1); }

void sb_printf(sbuf *s, const char *fmt, ...)
{
    char stack[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(stack, sizeof(stack), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n < sizeof(stack)) { sb_add(s, stack, (size_t)n); return; }

    char *big = (char *)malloc((size_t)n + 1);
    if (!big) return;
    va_start(ap, fmt);
    vsnprintf(big, (size_t)n + 1, fmt, ap);
    va_end(ap);
    sb_add(s, big, (size_t)n);
    free(big);
}

void sb_json_str(sbuf *s, const char *str)
{
    sb_putc(s, '"');
    if (!str) { sb_putc(s, '"'); return; }
    for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
        switch (*p) {
        case '"':  sb_puts(s, "\\\""); break;
        case '\\': sb_puts(s, "\\\\"); break;
        case '\n': sb_puts(s, "\\n");  break;
        case '\r': sb_puts(s, "\\r");  break;
        case '\t': sb_puts(s, "\\t");  break;
        case '\b': sb_puts(s, "\\b");  break;
        case '\f': sb_puts(s, "\\f");  break;
        default:
            if (*p < 0x20) sb_printf(s, "\\u%04x", (unsigned)*p);
            else sb_putc(s, (char)*p);
        }
    }
    sb_putc(s, '"');
}

const char *sb_cstr(sbuf *s) { return s->buf ? s->buf : ""; }

/* ------------------------------------------------------------------ files */

int util_file_exists(const char *path)
{
    if (!path) return 0;
    struct stat st;
    return stat(path, &st) == 0;
}

int util_is_dir(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    return (st.st_mode & S_IFMT) == S_IFDIR;
}

long util_file_size(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (long)st.st_size;
}

char *util_read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

int util_write_file(const char *path, const void *data, size_t len)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t wrote = fwrite(data, 1, len, f);
    fclose(f);
    return wrote == len ? 0 : -1;
}

int util_mkdir_p(const char *path)
{
    if (!path || !*path) return -1;
    char tmp[1024];
    size_t n = strlen(path);
    if (n >= sizeof(tmp)) return -1;
    memcpy(tmp, path, n + 1);

    size_t start = 0;
#ifdef _WIN32
    if (n >= 2 && tmp[1] == ':') start = 2;   /* skip "C:" */
#endif
    for (size_t i = start; i <= n; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\' || tmp[i] == '\0') {
            char save = tmp[i];
            tmp[i] = '\0';
            if (tmp[start] != '\0' && !util_is_dir(tmp)) {
                if (MKDIR(tmp) != 0 && !util_is_dir(tmp)) {
                    /* keep going: later segments may still be creatable */
                }
            }
            tmp[i] = save;
        }
    }
    return util_is_dir(path) ? 0 : -1;
}

uint64_t util_now_ms(void)
{
#ifdef _WIN32
    return (uint64_t)GetTickCount64();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)(ts.tv_nsec / 1000000);
#endif
}

int util_ends_with_ci(const char *s, const char *suffix)
{
    if (!s || !suffix) return 0;
    size_t ls = strlen(s), lf = strlen(suffix);
    if (lf > ls) return 0;
    const char *a = s + ls - lf;
    for (size_t i = 0; i < lf; i++)
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)suffix[i])) return 0;
    return 1;
}

char *util_strdup(const char *s)
{
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

void util_trim(char *s)
{
    if (!s) return;
    char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1])) s[--n] = '\0';
}

void util_basename(const char *path, char *out, size_t n)
{
    const char *base = path;
    for (const char *p = path; *p; p++)
        if (*p == '/' || *p == '\\') base = p + 1;
    size_t len = strlen(base);
    if (len >= n) len = n - 1;
    memcpy(out, base, len);
    out[len] = '\0';
}

/* ------------------------------------------------------------------ net */

int util_net_init(void)
{
#ifdef _WIN32
    WSADATA wsa;
    return WSAStartup(MAKEWORD(2, 2), &wsa);
#else
    return 0;
#endif
}

void util_net_shutdown(void)
{
#ifdef _WIN32
    WSACleanup();
#endif
}

void util_local_ip(char *out, size_t n)
{
    if (!out || n == 0) return;
    snprintf(out, n, "127.0.0.1");

    int fd = (int)socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return;

    struct sockaddr_in dst;
    memset(&dst, 0, sizeof(dst));
    dst.sin_family = AF_INET;
    dst.sin_port = htons(53);
    dst.sin_addr.s_addr = inet_addr("8.8.8.8");

    if (connect(fd, (struct sockaddr *)&dst, sizeof(dst)) == 0) {
        struct sockaddr_in local;
        socklen_t sl = sizeof(local);
        memset(&local, 0, sizeof(local));
        if (getsockname(fd, (struct sockaddr *)&local, &sl) == 0) {
            const char *ip = inet_ntoa(local.sin_addr);
            if (ip && strcmp(ip, "0.0.0.0") != 0) snprintf(out, n, "%s", ip);
        }
    }
    SOCK_CLOSE(fd);
}
