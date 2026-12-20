#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "ini.h"

double wall_clock(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void mkdir_p(const char* path) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = 0;
            assert(mkdir(tmp, 0777) == 0 || errno == EEXIST);
            *p = '/';
        }
    }
    assert(mkdir(tmp, 0777) == 0 || errno == EEXIST);
}

#include "puf_tel_extracted.h"

static uint16_t rd_u16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}
static uint32_t rd_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static uint64_t rd_u64(const uint8_t* p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}
static float rd_f32(const uint8_t* p) {
    float v;
    memcpy(&v, p, 4);
    return v;
}

static uint64_t ref_fnv1a(const char* env, const char* run_id) {
    uint64_t h = 14695981039346656037ULL;
    const char* parts[3] = {env, "/", run_id};
    for (int k = 0; k < 3; k++) {
        for (const unsigned char* s = (const unsigned char*)parts[k]; *s; s++) {
            h = (h ^ *s) * 1099511628211ULL;
        }
    }
    return h;
}

static int make_server_sock(const char* path) {
    unlink(path);
    int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    assert(fd >= 0);
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_UNIX;
    size_t slen = strlen(path);
    assert(slen < sizeof(addr.sun_path));
    memcpy(addr.sun_path, path, slen + 1);
    assert(bind(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0);
    assert(listen(fd, 8) == 0);
    return fd;
}

static int recv_frame(int fd, uint8_t* buf, size_t cap,
        uint8_t* type, uint16_t* aux, uint32_t* plen, uint32_t* seq) {
    ssize_t n = recv(fd, buf, cap, 0);
    if (n <= 0) {
        return -1;
    }
    assert(n >= 16);
    assert(rd_u32(buf) == 0x31465550u);
    *type = buf[4];
    assert(buf[5] == 0);
    *aux = rd_u16(buf + 6);
    *plen = rd_u32(buf + 8);
    *seq = rd_u32(buf + 12);
    assert((size_t)n == 16 + (size_t)*plen);
    return (int)n;
}

static void check_run_init(const uint8_t* p, uint32_t plen,
        const char* env, const char* run_id, const char* expect_cfg_key,
        const char* expect_cfg_val) {
    assert(plen >= 24);
    assert(rd_u64(p) == ref_fnv1a(env, run_id));
    assert(rd_u64(p + 8) > 1000000000000000000ULL);
    uint16_t el = rd_u16(p + 16);
    uint16_t rl = rd_u16(p + 18);
    uint16_t hl = rd_u16(p + 20);
    uint16_t ncfg = rd_u16(p + 22);
    size_t off = 24;
    assert(off + el + rl + hl <= plen);
    assert(el == strlen(env) && memcmp(p + off, env, el) == 0);
    off += el;
    assert(rl == strlen(run_id) && memcmp(p + off, run_id, rl) == 0);
    off += rl;
    off += hl;
    int found = 0;
    for (uint16_t i = 0; i < ncfg; i++) {
        assert(off + 4 <= plen);
        uint16_t kl = rd_u16(p + off);
        uint16_t vl = rd_u16(p + off + 2);
        off += 4;
        assert(off + kl + vl <= plen);
        if (kl == strlen(expect_cfg_key)
                && vl == strlen(expect_cfg_val)
                && memcmp(p + off, expect_cfg_key, kl) == 0
                && memcmp(p + off + kl, expect_cfg_val, vl) == 0) {
            found = 1;
        }
        off += kl + vl;
    }
    assert(off == plen);
    assert(found == 1);
}

static void check_schema_add(const uint8_t* p, uint32_t plen, uint16_t aux,
        uint16_t expect_first, uint16_t expect_count, const char** expect_keys) {
    assert(plen >= 4);
    assert(rd_u16(p) == expect_first);
    assert(rd_u16(p + 2) == expect_count);
    assert(aux == expect_count);
    size_t off = 4;
    for (uint16_t i = 0; i < expect_count; i++) {
        assert(off + 2 <= plen);
        uint16_t kl = rd_u16(p + off);
        off += 2;
        assert(off + kl <= plen);
        assert(kl == strlen(expect_keys[i]));
        assert(memcmp(p + off, expect_keys[i], kl) == 0);
        off += kl;
    }
    assert(off == plen);
}

int main(void) {
    char tmpdir[] = "/tmp/puf_tel_test_XXXXXX";
    assert(mkdtemp(tmpdir) != NULL);
    char sock_path[256], spec_unix[300], ckpt_path[256];
    snprintf(sock_path, sizeof(sock_path), "%s/tel.sock", tmpdir);
    snprintf(spec_unix, sizeof(spec_unix), "unix:%s", sock_path);
    snprintf(ckpt_path, sizeof(ckpt_path), "%s/model.bin", tmpdir);

    FILE* fp = fopen(ckpt_path, "wb");
    assert(fp != NULL);
    const char ckpt_bytes[] = "0123456789abcdef";
    assert(fwrite(ckpt_bytes, 1, 16, fp) == 16);
    fclose(fp);
    struct stat ckpt_st;
    assert(stat(ckpt_path, &ckpt_st) == 0);
    uint64_t expect_mtime = (uint64_t)ckpt_st.st_mtim.tv_sec * 1000000000ULL
        + (uint64_t)ckpt_st.st_mtim.tv_nsec;

    Ini ini = {0};
    Dict* base = puf_ini_section(&ini, "base", 1);
    puf_ini_set(base, "env_name", "nethack");
    puf_ini_set(base, "seed", "73");
    Dict* train = puf_ini_section(&ini, "train", 1);
    puf_ini_set(train, "learning_rate", "0.015");

    // 1. Off mode no-op
    PufTel off = {0};
    off.fd = -1;
    puf_tel_init(&off, &ini, "", "nethack", "noop");
    assert(off.mode == 0 && off.fd == -1);
    Dict d = {0};
    dict_set(&d, "SPS", 1234.0);
    puf_tel_tick(&off, &d, 100, 1.0f, 1);
    puf_tel_ckpt(&off, 100, 1, ckpt_path, "periodic");
    puf_tel_end(&off, 100, 1.0f, 1, 0, 0.5f);
    puf_tel_close(&off);
    assert(off.mode == 0 && off.fd == -1);
    printf("PASS: off mode no-op\n");

    // 2. Unix layout + incremental SCHEMA_ADD + NaN absent + CKPT + EVAL_FRAME + RUN_END
    int sfd = make_server_sock(sock_path);
    PufTel t = {0};
    puf_tel_init(&t, &ini, spec_unix, "nethack", "run_42");
    assert(t.mode == 1 && t.fd >= 0);
    int cfd = accept(sfd, NULL, NULL);
    assert(cfd >= 0);

    uint8_t rx[16384], type;
    uint16_t aux;
    uint32_t plen, seq;

    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 1 && aux == 0 && seq == 0);
    check_run_init(rx + 16, plen, "nethack", "run_42", "train.learning_rate", "0.015");

    // Tick 1: SPS, loss/pg
    Dict log1 = {0};
    dict_set(&log1, "SPS", 42000.0);
    dict_set(&log1, "loss/pg", -0.25);
    puf_tel_tick(&t, &log1, 10000000000ULL, 12.5f, 7);

    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 2 && seq == 1);
    const char* k1[] = {"SPS", "loss/pg"};
    check_schema_add(rx + 16, plen, aux, 0, 2, k1);

    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 3 && aux == 2 && seq == 2 && plen == 16 + 8);
    assert(rd_u64(rx + 16) == 10000000000ULL);
    assert(rd_f32(rx + 24) == 12.5f);
    assert(rd_u32(rx + 28) == 7);
    assert(rd_f32(rx + 32) == 42000.0f);
    assert(rd_f32(rx + 36) == -0.25f);

    // Tick 2: loss/pg missing (must encode NaN), env/score late key
    Dict log2 = {0};
    dict_set(&log2, "SPS", 43000.0);
    dict_set(&log2, "env/score", 3.5);
    puf_tel_tick(&t, &log2, 20000000000ULL, 13.5f, 8);

    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 2 && seq == 3);
    const char* k2[] = {"env/score"};
    check_schema_add(rx + 16, plen, aux, 2, 1, k2);

    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 3 && aux == 3 && seq == 4 && plen == 16 + 12);
    assert(rd_f32(rx + 32) == 43000.0f);
    assert(isnan(rd_f32(rx + 36)));
    assert(rd_f32(rx + 40) == 3.5f);

    // CKPT
    puf_tel_ckpt(&t, 20000000000ULL, 8, ckpt_path, "periodic");
    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 4 && aux == 0 && seq == 5);
    assert(rd_u64(rx + 16) == 20000000000ULL);
    assert(rd_u32(rx + 24) == 8);
    uint16_t pl = rd_u16(rx + 28), tl = rd_u16(rx + 30);
    assert(pl == strlen(ckpt_path) && tl == strlen("periodic"));
    assert(rd_u64(rx + 32) == 16);
    assert(rd_u64(rx + 40) == expect_mtime);
    assert(memcmp(rx + 48, ckpt_path, pl) == 0);
    assert(memcmp(rx + 48 + pl, "periodic", tl) == 0);
    assert(plen == (uint32_t)(32 + pl + tl));

    // Large EVAL_FRAME via puf_tel_write_frame (> 8192 bytes)
    uint8_t big[12000];
    memset(big, 0x5a, sizeof(big));
    puf_tel_write_frame(&t, 5, 0, 1, big, sizeof(big));
    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 5 && aux == 1 && plen == sizeof(big) && seq == 6);
    assert(memcmp(rx + 16, big, sizeof(big)) == 0);

    // RUN_END
    puf_tel_end(&t, 20000000000ULL, 14.25f, 8, 1, 9.75f);
    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 6 && aux == 0 && plen == 24 && seq == 7);
    assert(rd_u64(rx + 16) == 20000000000ULL);
    assert(rd_f32(rx + 24) == 14.25f);
    assert(rd_u32(rx + 28) == 8);
    assert(rd_u32(rx + 32) == 1);
    assert(rd_f32(rx + 36) == 9.75f);
    printf("PASS: exact LE layout for RUN_INIT, SCHEMA_ADD, TICK, CKPT, EVAL_FRAME, RUN_END\n");

    // 3. EAGAIN drop + seq gap detection
    int rcvbuf = 4096;
    assert(setsockopt(cfd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf)) == 0);
    int sndbuf = 4096;
    assert(setsockopt(t.fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf)) == 0);
    uint32_t seq_before = t.seq;
    double t0 = wall_clock();
    int sent_ticks = 200;
    for (int i = 0; i < sent_ticks; i++) {
        puf_tel_tick(&t, &log2, (uint64_t)i, (float)i, (uint32_t)i);
    }
    assert(wall_clock() - t0 < 1.0);
    assert(t.seq == seq_before + (uint32_t)sent_ticks);

    int flags = fcntl(cfd, F_GETFL, 0);
    assert(fcntl(cfd, F_SETFL, flags | O_NONBLOCK) == 0);
    int got = 0;
    while (recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq) > 0) {
        assert(type == 3);
        got++;
    }
    assert(got < sent_ticks);
    assert(seq < t.seq - 1 || got == 0);
    printf("PASS: EAGAIN drop + seq gap (sent=%d, received=%d, seq_end=%u)\n",
        sent_ticks, got, t.seq);

    // 4. EPIPE lazy reconnect + RUN_INIT/SCHEMA_ADD replay (including late key while offline)
    close(cfd);
    assert(fcntl(sfd, F_SETFL, fcntl(sfd, F_GETFL, 0) | O_NONBLOCK) == 0);
    // First send hits EPIPE/ECONNRESET, closes fd, sets next_retry = now + 5.0
    puf_tel_tick(&t, &log2, 999, 20.0f, 9);
    assert(t.fd == -1);
    uint32_t seq_after_epipe = t.seq;
    // Key learned while disconnected must be included on replay
    Dict log3 = {0};
    dict_set(&log3, "SPS", 50000.0);
    dict_set(&log3, "env/gold", 77.0);
    puf_tel_tick(&t, &log3, 1000, 21.0f, 10);
    assert(t.fd == -1 && t.seq == seq_after_epipe + 1);

    // Wait past 5.0s retry window
    struct timespec nap = {5, 150000000L};
    nanosleep(&nap, NULL);
    puf_tel_tick(&t, &log3, 1001, 26.0f, 11);
    assert(t.fd >= 0);

    cfd = accept(sfd, NULL, NULL);
    assert(cfd >= 0);
    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 1 && aux == 0);
    check_run_init(rx + 16, plen, "nethack", "run_42", "base.seed", "73");

    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 2 && aux == 4);
    const char* kall[] = {"SPS", "loss/pg", "env/score", "env/gold"};
    check_schema_add(rx + 16, plen, aux, 0, 4, kall);

    recv_frame(cfd, rx, sizeof(rx), &type, &aux, &plen, &seq);
    assert(type == 3 && aux == 4);
    assert(rd_u64(rx + 16) == 1001);
    assert(rd_f32(rx + 32) == 50000.0f);
    assert(isnan(rd_f32(rx + 36)));
    assert(isnan(rd_f32(rx + 40)));
    assert(rd_f32(rx + 44) == 77.0f);
    printf("PASS: EPIPE lazy reconnect + RUN_INIT/SCHEMA_ADD full replay\n");

    puf_tel_close(&t);
    close(cfd);
    close(sfd);

    // 5. Directory .puf fallback file output
    char puf_root[256], puf_file[512];
    snprintf(puf_root, sizeof(puf_root), "%s/puf_dir", tmpdir);
    snprintf(puf_file, sizeof(puf_file), "%s/nethack/file_run.puf", puf_root);
    PufTel ft = {0};
    puf_tel_init(&ft, &ini, puf_root, "nethack", "file_run");
    assert(ft.mode == 2 && ft.fd >= 0);
    puf_tel_tick(&ft, &log1, 500, 2.5f, 3);
    puf_tel_ckpt(&ft, 500, 3, ckpt_path, "final");
    puf_tel_end(&ft, 500, 3.0f, 3, 0, 4.2f);
    puf_tel_close(&ft);

    FILE* pf = fopen(puf_file, "rb");
    assert(pf != NULL);
    uint8_t expect_types[] = {1, 2, 3, 4, 6};
    for (int i = 0; i < 5; i++) {
        uint8_t hdr[16];
        assert(fread(hdr, 1, 16, pf) == 16);
        assert(rd_u32(hdr) == 0x31465550u);
        assert(hdr[4] == expect_types[i]);
        assert(rd_u32(hdr + 12) == (uint32_t)i);
        uint32_t len = rd_u32(hdr + 8);
        assert(len < sizeof(rx));
        if (len > 0) {
            assert(fread(rx, 1, len, pf) == len);
        }
        if (i == 0) {
            check_run_init(rx, len, "nethack", "file_run", "base.env_name", "nethack");
        } else if (i == 4) {
            assert(len == 24 && rd_f32(rx + 20) == 4.2f);
        }
    }
    assert(fgetc(pf) == EOF);
    fclose(pf);
    printf("PASS: .puf directory fallback file output\n");

    dict_clear(&d);
    dict_clear(&log1);
    dict_clear(&log2);
    dict_clear(&log3);
    puf_ini_free(&ini);
    unlink(sock_path);
    unlink(ckpt_path);
    unlink(puf_file);
    return 0;
}
