/* Full-duplex inference on a phone or a board. All text is UTF-8.
 *
 *     char error[256], text[256]; int tokens, kind;
 *     dx_session *s = dx_open("qwen.dxe", "Be brief.", 0, 4096, 0, error, sizeof error);
 *     dx_hear(s, "What is the");           // as the user talks; the model reads along
 *     dx_hear(s, " capital of France?");
 *     dx_commit(s);                        // the user is done
 *     while ((kind = dx_next(s, text, sizeof text, &tokens, 1000)) == DX_TEXT || kind == DX_NOTHING) fputs(text, stdout);
 *     dx_close(s);
 *
 * dx_next may be called from another thread than the rest, but only from one. */
#ifndef DUPLEX_EDGE_H
#define DUPLEX_EDGE_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct dx_session dx_session;

enum { DX_FAILED = -1, DX_NOTHING = 0, DX_TEXT = 1, DX_STOPPED = 2, DX_TOO_LONG = 3, DX_INTERRUPTED = 4 };

/* path: a file made by `duplex-edge pack`. system: instructions, or NULL. threads: 0 for as many as there are fast cores.
 * max_len: tokens in the conversation; the oldest turns are forgotten beyond that. queue: whether input during an answer
 * waits for its end, rather than stopping it. Returns NULL and says why in error if it fails. */
dx_session *dx_open(const char *path, const char *system, int threads, int max_len, int queue, char *error, size_t size);

/* None of these four wait. */
void dx_hear(const dx_session *s, const char *text);
void dx_commit(const dx_session *s);
void dx_played(const dx_session *s, int tokens);    /* the user has heard so many tokens of the answer */
void dx_interrupt(const dx_session *s, int heard);  /* of its tokens, or -1 for what dx_played said, or all */

/* Waits up to wait_ms for the next event and returns its kind. tokens: of the answer so far, or remembered of it if it
 * is over. DX_TEXT can come with an empty text, while a character is incomplete. */
int dx_next(const dx_session *s, char *text, size_t size, int *tokens, int wait_ms);

void dx_close(dx_session *s);

#ifdef __cplusplus
}
#endif
#endif
