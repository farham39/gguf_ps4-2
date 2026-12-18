/* httpd.h - tiny blocking HTTP/1.1 server (one thread per connection) */
#ifndef PS4LLM_HTTPD_H
#define PS4LLM_HTTPD_H

#include <stddef.h>

typedef struct http_req http_req;
typedef void (*http_handler)(http_req *r);

/* Starts the server on 0.0.0.0:port in a background thread. 0 = ok. */
int  httpd_start(int port, http_handler handler);
void httpd_stop(void);
int  httpd_port(void);

const char *http_method(const http_req *r);
const char *http_path(const http_req *r);
const char *http_query(const http_req *r);
const char *http_header(const http_req *r, const char *name);
const char *http_client(const http_req *r);
long        http_content_length(const http_req *r);

/* Reads the whole request body (JSON). Caller frees *out. 0 = ok. */
int  http_read_body(http_req *r, char **out, size_t *out_len, size_t max_len);
/* Reads exactly n raw bytes from the body stream (used for file upload). */
int  http_read_raw(http_req *r, void *buf, size_t n);

void http_reply(http_req *r, int code, const char *ctype, const void *body, size_t len);
void http_reply_str(http_req *r, int code, const char *ctype, const char *body);
void http_reply_json(http_req *r, int code, const char *json);
void http_reply_error(http_req *r, int code, const char *msg);

int  http_stream_begin(http_req *r, const char *ctype);
int  http_stream_write(http_req *r, const void *data, size_t len);
int  http_stream_puts(http_req *r, const char *s);
void http_stream_end(http_req *r);

#endif
