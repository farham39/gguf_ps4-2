/* threads.h - pthreads on PS4/Linux/macOS, tiny Win32 shim on Windows */
#ifndef PS4LLM_THREADS_H
#define PS4LLM_THREADS_H

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <process.h>
#  include <stdlib.h>

typedef HANDLE pthread_t;
/* SRWLOCK is valid when zero-initialised, so static PTHREAD_MUTEX_INITIALIZER works */
typedef SRWLOCK pthread_mutex_t;
#define PTHREAD_MUTEX_INITIALIZER {0}

typedef struct {
    void *(*fn)(void *);
    void *arg;
} ps4llm_win_thread;

static unsigned __stdcall ps4llm_win_tramp(void *p)
{
    ps4llm_win_thread *t = (ps4llm_win_thread *)p;
    void *(*fn)(void *) = t->fn;
    void *arg = t->arg;
    free(t);
    fn(arg);
    return 0;
}

static inline int pthread_create(pthread_t *th, const void *attr, void *(*fn)(void *), void *arg)
{
    (void)attr;
    ps4llm_win_thread *t = (ps4llm_win_thread *)malloc(sizeof(*t));
    if (!t) return -1;
    t->fn = fn;
    t->arg = arg;
    HANDLE h = (HANDLE)_beginthreadex(NULL, 0, ps4llm_win_tramp, t, 0, NULL);
    if (!h) { free(t); return -1; }
    *th = h;
    return 0;
}

static inline int pthread_detach(pthread_t th) { CloseHandle(th); return 0; }
static inline int pthread_mutex_init(pthread_mutex_t *m, const void *attr)
{
    (void)attr;
    InitializeSRWLock(m);
    return 0;
}
static inline int pthread_mutex_lock(pthread_mutex_t *m)   { AcquireSRWLockExclusive(m); return 0; }
static inline int pthread_mutex_trylock(pthread_mutex_t *m)
{
    return TryAcquireSRWLockExclusive(m) ? 0 : 1;
}
static inline int pthread_mutex_unlock(pthread_mutex_t *m) { ReleaseSRWLockExclusive(m); return 0; }
static inline int pthread_mutex_destroy(pthread_mutex_t *m){ (void)m; return 0; }

#else /* PS4 (OpenOrbis newlib) / Linux / macOS */

#include <pthread.h>

#endif

#endif
