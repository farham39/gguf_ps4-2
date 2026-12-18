/* json.h - tiny JSON DOM parser (no dependencies, works on PS4) */
#ifndef PS4LLM_JSON_H
#define PS4LLM_JSON_H

#include <stddef.h>

typedef enum {
    JSON_NULL = 0,
    JSON_BOOL,
    JSON_NUM,
    JSON_STR,
    JSON_ARR,
    JSON_OBJ
} json_type;

typedef struct json_value json_value;

struct json_value {
    json_type   type;
    int         boolean;
    double      num;
    char       *str;       /* JSON_STR */
    json_value **items;    /* JSON_ARR / JSON_OBJ values */
    char      **keys;      /* JSON_OBJ keys */
    int         count;
};

json_value *json_parse(const char *text, size_t len);
void        json_free(json_value *v);

json_value *json_get(const json_value *obj, const char *key);
int         json_is_type(const json_value *v, json_type t);
const char *json_string(const json_value *v, const char *def);
double      json_number(const json_value *v, double def);
int         json_boolval(const json_value *v, int def);

#endif
