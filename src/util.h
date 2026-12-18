/* util.h - small helpers shared by the whole app (PS4 + host builds) */
#ifndef PS4LLM_UTIL_H
#define PS4LLM_UTIL_H

#include <stddef.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  define SOCK_CLOSE(fd) closesocket(fd)
#else
#  include <sys/socket.h>
#  include <netinet/in.h>
#  include <arpa/inet.h>
#  include <unistd.h>
#  define SOCK_CLOSE(fd) close(fd)
#endif

/* ---------- growable string buffer ---------- */
typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} sbuf;

void        sb_init(sbuf *s);
void        sb_free(sbuf *s);
void        sb_clear(sbuf *s);
void        sb_reserve(sbuf *s, size_t need);
void        sb_add(sbuf *s, const char *data, size_t n);
void        sb_puts(sbuf *s, const char *str);
void        sb_putc(sbuf *s, char c);
void        sb_printf(sbuf *s, const char *fmt, ...);
/* writes a quoted, escaped JSON string (with surrounding quotes) */
void        sb_json_str(sbuf *s, const char *str);
const char *sb_cstr(sbuf *s);

/* ---------- misc ---------- */
int         util_file_exists(const char *path);
long        util_file_size(const char *path);
char       *util_read_file(const char *path, size_t *out_len);
int         util_write_file(const char *path, const void *data, size_t len);
int         util_mkdir_p(const char *path);
int         util_is_dir(const char *path);
uint64_t    util_now_ms(void);
int         util_ends_with_ci(const char *s, const char *suffix);
char       *util_strdup(const char *s);
void        util_trim(char *s);
void        util_basename(const char *path, char *out, size_t n);
int         util_net_init(void);       /* WSAStartup on Windows, no-op elsewhere */
void        util_net_shutdown(void);
/* local IPv4 address of the machine (the address phones should use) */
void        util_local_ip(char *out, size_t n);

#ifdef __cplusplus
}
#endif

#endif
