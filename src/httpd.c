#include "httpd.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "threads.h"
#include <errno.h>

#define MAX_HEADERS   64
#define HDR_BUF_SIZE  32768

struct http_req {
    int      fd;
    char     method[16];
    char     path[1024];
    char     query[1024];
    char    *raw_hdrs;
    size_t   raw_hdrs_len;
    long     content_length;
    long     body_read;
    char    *prebody;        /* body bytes that arrived with the headers */
    size_t   prebody_len;
    size_t   prebody_pos;
    int      responded;
    int      streaming;
    char     client[64];
    /* per-request header lookup buffer (was __thread; TLS is broken on the
       OpenOrbis PIE toolchain, so keep it per-connection instead) */
    char     header_value[512];
};

static int             g_listen_fd = -1;
static int             g_port = 0;
static http_handler    g_handler = NULL;
static volatile int    g_running = 0;
static pthread_t       g_thread;

/* ------------------------------------------------------------ low level */

static int send_all(int fd, const void *data, size_t len)
{
    const char *p = (const char *)data;
    size_t sent = 0;
    while (sent < len) {
        int n = (int)send(fd, p + sent, (int)(len - sent), 0);
        if (n < 0) {
#ifdef _WIN32
            if (WSAGetLastError() == WSAEINTR) continue;
#else
            if (errno == EINTR) continue;
#endif
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int recv_some(int fd, char *buf, int cap)
{
    for (;;) {
        int n = (int)recv(fd, buf, cap, 0);
        if (n < 0) {
#ifdef _WIN32
            if (WSAGetLastError() == WSAEINTR) continue;
#else
            if (errno == EINTR) continue;
#endif
        }
        return n;
    }
}

static const char *status_text(int code)
{
    switch (code) {
    case 200: return "OK";
    case 201: return "Created";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default:  return "OK";
    }
}

/* ------------------------------------------------------------ parsing */

static void parse_request(http_req *r, const char *head, size_t len)
{
    /* request line */
    const char *line_end = strstr(head, "\r\n");
    if (!line_end) line_end = head + len;

    const char *sp1 = memchr(head, ' ', (size_t)(line_end - head));
    if (sp1) {
        size_t mlen = (size_t)(sp1 - head);
        if (mlen >= sizeof(r->method)) mlen = sizeof(r->method) - 1;
        memcpy(r->method, head, mlen);
        r->method[mlen] = '\0';

        const char *url = sp1 + 1;
        const char *sp2 = memchr(url, ' ', (size_t)(line_end - url));
        size_t ulen = sp2 ? (size_t)(sp2 - url) : (size_t)(line_end - url);

        const char *q = memchr(url, '?', ulen);
        size_t plen = q ? (size_t)(q - url) : ulen;
        if (plen >= sizeof(r->path)) plen = sizeof(r->path) - 1;
        memcpy(r->path, url, plen);
        r->path[plen] = '\0';

        if (q) {
            size_t qlen = ulen - plen - 1;
            if (qlen >= sizeof(r->query)) qlen = sizeof(r->query) - 1;
            memcpy(r->query, q + 1, qlen);
            r->query[qlen] = '\0';
        }
    }

    const char *cl = http_header(r, "Content-Length");
    r->content_length = cl ? atol(cl) : 0;
    if (r->content_length < 0) r->content_length = 0;
}

const char *http_header(const http_req *r, const char *name)
{
    /* No __thread / thread_local here: the OpenOrbis -pie runtime does not
       initialise TLS for eboots, so any TLS access can crash the console.
       Each connection owns its own http_req, so this buffer is already
       thread-safe without TLS. */
    http_req *rr = (http_req *)r;
    if (!r || !r->raw_hdrs || !name) return NULL;
    char *value = rr->header_value;

    size_t nlen = strlen(name);
    const char *p = r->raw_hdrs;
    /* skip the request line */
    const char *nl = strstr(p, "\r\n");
    if (!nl) return NULL;
    p = nl + 2;

    while (*p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol || eol == p) break;
        const char *colon = memchr(p, ':', (size_t)(eol - p));
        if (colon) {
            size_t klen = (size_t)(colon - p);
            if (klen == nlen) {
                size_t i = 0;
                for (; i < nlen; i++) {
                    char a = p[i], b = name[i];
                    if (a >= 'A' && a <= 'Z') a = (char)(a + 32);
                    if (b >= 'A' && b <= 'Z') b = (char)(b + 32);
                    if (a != b) break;
                }
                if (i == nlen) {
                    const char *v = colon + 1;
                    while (v < eol && (*v == ' ' || *v == '\t')) v++;
                    const char *ve = eol;
                    while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
                    size_t vlen = (size_t)(ve - v);
                    if (vlen >= sizeof(rr->header_value)) vlen = sizeof(rr->header_value) - 1;
                    memcpy(value, v, vlen);
                    value[vlen] = '\0';
                    return value;
                }
            }
        }
        p = eol + 2;
    }
    return NULL;
}

const char *http_method(const http_req *r) { return r ? r->method : ""; }
const char *http_path(const http_req *r) { return r ? r->path : ""; }
const char *http_query(const http_req *r) { return r ? r->query : ""; }
const char *http_client(const http_req *r) { return r ? r->client : ""; }
long http_content_length(const http_req *r) { return r ? r->content_length : 0; }

/* ------------------------------------------------------------ body */

int http_read_raw(http_req *r, void *buf, size_t n)
{
    char *p = (char *)buf;
    size_t got = 0;

    /* serve whatever was buffered together with the request headers first */
    if (r->prebody && r->prebody_pos < r->prebody_len) {
        size_t avail = r->prebody_len - r->prebody_pos;
        size_t take = avail < n ? avail : n;
        memcpy(p, r->prebody + r->prebody_pos, take);
        r->prebody_pos += take;
        got = take;
        r->body_read += (long)take;
    }

    while (got < n) {
        int rd = recv_some(r->fd, p + got, (int)(n - got));
        if (rd <= 0) return -1;
        got += (size_t)rd;
        r->body_read += rd;
    }
    return 0;
}

int http_read_body(http_req *r, char **out, size_t *out_len, size_t max_len)
{
    if (out) *out = NULL;
    if (out_len) *out_len = 0;
    if (!r) return -1;

    if (r->content_length > (long)max_len) return -2;
    size_t len = (size_t)r->content_length;
    char *buf = (char *)malloc(len + 1);
    if (!buf) return -1;
    if (len > 0 && http_read_raw(r, buf, len) != 0) { free(buf); return -1; }
    buf[len] = '\0';
    if (out) *out = buf;
    if (out_len) *out_len = len;
    return 0;
}

/* ------------------------------------------------------------ responses */

static int send_head(http_req *r, int code, const char *ctype, long len, int streaming)
{
    sbuf h;
    sb_init(&h);
    sb_printf(&h, "HTTP/1.1 %d %s\r\n", code, status_text(code));
    if (ctype) sb_printf(&h, "Content-Type: %s\r\n", ctype);
    if (len >= 0) sb_printf(&h, "Content-Length: %ld\r\n", len);
    sb_puts(&h, "Access-Control-Allow-Origin: *\r\n");
    sb_puts(&h, "Access-Control-Allow-Headers: *\r\n");
    sb_puts(&h, "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
    sb_puts(&h, "Cache-Control: no-store\r\n");
    if (streaming) {
        sb_puts(&h, "X-Accel-Buffering: no\r\n");
        sb_puts(&h, "Connection: close\r\n");
    } else {
        sb_puts(&h, "Connection: close\r\n");
    }
    sb_puts(&h, "\r\n");
    int rc = send_all(r->fd, sb_cstr(&h), h.len);
    sb_free(&h);
    return rc;
}

void http_reply(http_req *r, int code, const char *ctype, const void *body, size_t len)
{
    if (!r || r->responded) return;
    r->responded = 1;
    if (code == 204) { send_head(r, 204, NULL, -1, 0); return; }
    if (send_head(r, code, ctype ? ctype : "text/plain; charset=utf-8", (long)len, 0) != 0) return;
    if (len > 0 && body) send_all(r->fd, body, len);
}

void http_reply_str(http_req *r, int code, const char *ctype, const char *body)
{
    http_reply(r, code, ctype, body, body ? strlen(body) : 0);
}

void http_reply_json(http_req *r, int code, const char *json)
{
    http_reply(r, code, "application/json; charset=utf-8", json, json ? strlen(json) : 0);
}

void http_reply_error(http_req *r, int code, const char *msg)
{
    sbuf sb;
    sb_init(&sb);
    sb_puts(&sb, "{\"error\":{\"message\":");
    sb_json_str(&sb, msg ? msg : "error");
    sb_printf(&sb, ",\"type\":\"server_error\",\"code\":%d}}\n", code);
    http_reply_json(r, code, sb_cstr(&sb));
    sb_free(&sb);
}

int http_stream_begin(http_req *r, const char *ctype)
{
    if (!r || r->responded) return -1;
    r->responded = 1;
    r->streaming = 1;
    return send_head(r, 200, ctype ? ctype : "text/event-stream; charset=utf-8", -1, 1);
}

int http_stream_write(http_req *r, const void *data, size_t len)
{
    if (!r || !r->streaming) return -1;
    return send_all(r->fd, data, len);
}

int http_stream_puts(http_req *r, const char *s)
{
    return http_stream_write(r, s, s ? strlen(s) : 0);
}

void http_stream_end(http_req *r)
{
    if (!r) return;
    r->streaming = 0;
    r->responded = 1;
}

/* ------------------------------------------------------------ server */

static void handle_conn(http_req *r)
{
    /* Heap (not stack): PS4 connection threads should not need a big stack. */
    char *head = (char *)malloc(HDR_BUF_SIZE);
    if (!head) return;
    int used = 0;

    for (;;) {
        if (used >= HDR_BUF_SIZE - 1) { free(head); return; }    /* header too large */
        int n = recv_some(r->fd, head + used, HDR_BUF_SIZE - 1 - used);
        if (n <= 0) { free(head); return; }
        used += n;
        head[used] = '\0';
        if (strstr(head, "\r\n\r\n")) break;
    }

    /* split headers / body start */
    char *sep = strstr(head, "\r\n\r\n");
    size_t head_len = (size_t)(sep - head) + 4;

    r->raw_hdrs = (char *)malloc(head_len + 1);
    if (!r->raw_hdrs) { free(head); return; }
    memcpy(r->raw_hdrs, head, head_len);
    r->raw_hdrs[head_len] = '\0';
    r->raw_hdrs_len = head_len;

    parse_request(r, r->raw_hdrs, head_len);

    if (strcmp(r->method, "OPTIONS") == 0) {
        http_reply(r, 204, NULL, NULL, 0);
        free(r->raw_hdrs);
        r->raw_hdrs = NULL;
        free(head);
        return;
    }

    /* bytes of the body that already arrived with the headers */
    int extra = used - (int)head_len;
    if (extra > 0) {
        r->prebody = (char *)malloc((size_t)extra);
        if (r->prebody) {
            memcpy(r->prebody, head + head_len, (size_t)extra);
            r->prebody_len = (size_t)extra;
            r->prebody_pos = 0;
        }
    }
    free(head);

    g_handler(r);

    if (!r->responded) http_reply_error(r, 500, "handler produced no response");

    free(r->prebody);
    r->prebody = NULL;
    free(r->raw_hdrs);
    r->raw_hdrs = NULL;
}

/* how many body bytes the client sent but nobody has read yet */
static long unread_body(const http_req *r)
{
    long rem = r->content_length - r->body_read;
    if (r->prebody) rem -= (long)(r->prebody_len - r->prebody_pos);
    return rem > 0 ? rem : 0;
}

/* Drain an unread request body before closing: closing a socket with unread
   data makes Windows send RST and the client never sees our error reply. */
static void drain_body(http_req *r)
{
    long rem = unread_body(r);
    if (rem <= 0 || rem > 16L * 1024 * 1024) return;
    const size_t cap = 8192;
    char *buf = (char *)malloc(cap);
    if (!buf) return;
    while (rem > 0) {
        int want = rem > (long)cap ? (int)cap : (int)rem;
        int n = recv_some(r->fd, buf, want);
        if (n <= 0) break;
        rem -= n;
    }
    free(buf);
}

/* OpenOrbis gives new threads a very small default stack.  Request handlers
   run llama.cpp (model loading + inference) on these threads, so give them
   explicit room instead of relying on the tiny default. */
#define CONN_THREAD_STACK   (4u * 1024u * 1024u)
#define LISTEN_THREAD_STACK (256u * 1024u)

#ifndef _WIN32
static int spawn_thread_with_attr(pthread_t *th, void *(*fn)(void *), void *arg,
                                  size_t stack_size, int detached)
{
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return -1;
    int got_detached = 0;
    if (stack_size > 0) pthread_attr_setstacksize(&attr, stack_size);
    if (detached &&
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) == 0) {
        got_detached = 1;
    }
    int rc = pthread_create(th, &attr, fn, arg);
    pthread_attr_destroy(&attr);
    if (rc == 0 && detached && !got_detached) pthread_detach(*th);
    return rc;
}
#endif

static int spawn_thread(pthread_t *th, void *(*fn)(void *), void *arg,
                        size_t stack_size, int detached)
{
#ifdef _WIN32
    (void)stack_size;
    int rc = pthread_create(th, NULL, fn, arg);
    if (rc == 0 && detached) pthread_detach(*th);
    return rc;
#else
    int rc = spawn_thread_with_attr(th, fn, arg, stack_size, detached);
    if (rc != 0 && stack_size > 1024u * 1024u) {
        rc = spawn_thread_with_attr(th, fn, arg, 1024u * 1024u, detached);
    }
    if (rc != 0) {
        rc = pthread_create(th, NULL, fn, arg);
        if (rc == 0 && detached) pthread_detach(*th);
    }
    return rc;
#endif
}

static void *conn_thread(void *arg)
{
    http_req *r = (http_req *)arg;
    handle_conn(r);
    drain_body(r);
    SOCK_CLOSE(r->fd);
    free(r);
    return NULL;
}

static void *listen_thread(void *arg)
{
    (void)arg;
    while (g_running) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int fd = (int)accept(g_listen_fd, (struct sockaddr *)&cli, &clen);
        if (fd < 0) {
            if (!g_running) break;
            continue;
        }

        http_req *r = (http_req *)calloc(1, sizeof(http_req));
        if (!r) { SOCK_CLOSE(fd); continue; }
        r->fd = fd;
        r->content_length = 0;
        snprintf(r->client, sizeof(r->client), "%s", inet_ntoa(cli.sin_addr));

        pthread_t th;
        if (spawn_thread(&th, conn_thread, r, CONN_THREAD_STACK, 1) == 0) {
            /* spawned (usually detached via attr) */
        } else {
            conn_thread(r);
        }
    }
    return NULL;
}

int httpd_start(int port, http_handler handler)
{
    g_handler = handler;
    g_port = port;

    int fd = (int)socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((unsigned short)port);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) { SOCK_CLOSE(fd); return -2; }
    if (listen(fd, 16) != 0) { SOCK_CLOSE(fd); return -3; }

    g_listen_fd = fd;
    g_running = 1;
    if (spawn_thread(&g_thread, listen_thread, NULL, LISTEN_THREAD_STACK, 0) != 0) {
        g_running = 0;
        SOCK_CLOSE(fd);
        return -4;
    }
    return 0;
}

void httpd_stop(void)
{
    if (!g_running) return;
    g_running = 0;
    if (g_listen_fd >= 0) { SOCK_CLOSE(g_listen_fd); g_listen_fd = -1; }
}

int httpd_port(void) { return g_port; }
