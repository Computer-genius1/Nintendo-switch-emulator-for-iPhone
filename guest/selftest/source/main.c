// Exercises the emulated system from inside a real homebrew program. Each check is reported
// with svcOutputDebugString; tests/run_guest_tests.sh compares the output.
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <switch.h>
#include <math.h>
#include <opus/opus_multistream.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static int failures;
static void say(const char* f, ...) { char b[200]; va_list a; va_start(a, f); int n = vsnprintf(b, sizeof b, f, a); va_end(a); svcOutputDebugString(b, n); }
#define CHECK(name, cond) do { bool ok_ = (cond); failures += !ok_; say("%s %s", ok_ ? "PASS" : "FAIL", name); } while (0)

static Mutex mutex;
static CondVar cv;
static int counter, queue_len, produced, consumed;
static __thread int tls_value = 7;
static bool tls_ok = true;

static void adder(void* arg) {
    (void)arg;
    if (tls_value != 7) tls_ok = false;
    tls_value = 9;
    for (int i = 0; i < 20000; i++) { mutexLock(&mutex); counter++; mutexUnlock(&mutex); }
}
static void producer(void* arg) {
    (void)arg;
    for (int i = 0; i < 500; i++) {
        mutexLock(&mutex); queue_len++; produced++; condvarWakeOne(&cv); mutexUnlock(&mutex);
        if (i % 100 == 0) svcSleepThread(1000000);
    }
}
static void consumer(void* arg) {
    (void)arg;
    for (int i = 0; i < 500; i++) {
        mutexLock(&mutex);
        while (!queue_len) condvarWait(&cv, &mutex);
        queue_len--; consumed++;
        mutexUnlock(&mutex);
    }
}
static void threads(void) {
    Thread t[4];
    bool ok = true;
    mutexInit(&mutex); condvarInit(&cv);
    for (int i = 0; i < 4; i++) ok &= R_SUCCEEDED(threadCreate(&t[i], adder, NULL, NULL, 0x4000, 0x2c, -2)) && R_SUCCEEDED(threadStart(&t[i]));
    for (int i = 0; i < 4; i++) { ok &= R_SUCCEEDED(threadWaitForExit(&t[i])); threadClose(&t[i]); }
    CHECK("threads created and joined", ok);
    CHECK("mutex protects a counter", counter == 80000);
    CHECK("thread-local variables", tls_ok && tls_value == 7);
    threadCreate(&t[0], consumer, NULL, NULL, 0x4000, 0x2b, -2); threadCreate(&t[1], producer, NULL, NULL, 0x4000, 0x2d, -2);
    threadStart(&t[0]); threadStart(&t[1]);
    for (int i = 0; i < 2; i++) { threadWaitForExit(&t[i]); threadClose(&t[i]); }
    CHECK("condition variable hand-off", produced == 500 && consumed == 500 && queue_len == 0);
    u64 a = armGetSystemTick();
    mutexLock(&mutex); Result r = condvarWaitTimeout(&cv, &mutex, 20000000); mutexUnlock(&mutex);
    u64 ns = armTicksToNs(armGetSystemTick() - a);
    CHECK("condition variable timeout", R_FAILED(r) && ns >= 19000000 && ns < 500000000);
    u64 before = armGetSystemTick(); svcSleepThread(30000000); ns = armTicksToNs(armGetSystemTick() - before);
    CHECK("sleep duration", ns >= 29000000 && ns < 500000000);
}
static void files(void) {
    char b[64] = {0};
    CHECK("romfs mounts", R_SUCCEEDED(romfsInit()));
    FILE* f = fopen("romfs:/hello.txt", "r");
    CHECK("romfs file contents", f && fgets(b, sizeof b, f) && !strcmp(b, "asset file contents\n"));
    if (f) fclose(f);
    mkdir("sdmc:/selftest", 0777);
    f = fopen("sdmc:/selftest/a.txt", "w");
    CHECK("create a file", f && fprintf(f, "saved %d", 42) == 8 && !fclose(f));
    f = fopen("sdmc:/selftest/a.txt", "a"); if (f) { fputs("!", f); fclose(f); }
    memset(b, 0, sizeof b);
    f = fopen("sdmc:/selftest/a.txt", "r");
    CHECK("append and read back", f && fread(b, 1, sizeof b, f) == 9 && !strcmp(b, "saved 42!"));
    if (f) fclose(f);
    struct stat st;
    CHECK("stat size", !stat("sdmc:/selftest/a.txt", &st) && st.st_size == 9);
    CHECK("rename", !rename("sdmc:/selftest/a.txt", "sdmc:/selftest/b.txt") && stat("sdmc:/selftest/a.txt", &st));
    int n = 0; bool found = false;
    DIR* d = opendir("sdmc:/selftest");
    for (struct dirent* e; d && (e = readdir(d));) { n++; found |= !strcmp(e->d_name, "b.txt"); }
    if (d) closedir(d);
    CHECK("list a directory", n == 1 && found);
    CHECK("delete", !unlink("sdmc:/selftest/b.txt") && !rmdir("sdmc:/selftest"));
    // Raw requests skip the path clean-up done by the C library.
    FsFileSystem* sd = fsdevGetDeviceFileSystem("sdmc");
    FsFile h;
    char up[FS_MAX_PATH] = "/../outside.txt", link[FS_MAX_PATH] = "/link/secret.txt", rom[FS_MAX_PATH] = "/program.nro";
    CHECK("cannot create files outside the card", R_FAILED(fsFsCreateFile(sd, up, 1, 0)));
    CHECK("cannot read files outside the card", R_FAILED(fsFsOpenFile(sd, up, FsOpenMode_Read, &h)));
    CHECK("cannot follow links out of the card", R_FAILED(fsFsOpenFile(sd, link, FsOpenMode_Read, &h)));
    CHECK("cannot modify the program file", R_FAILED(fsFsOpenFile(sd, rom, FsOpenMode_Write, &h)) && R_FAILED(fsFsDeleteFile(sd, rom)));
}
static void misc(void) {
    volatile double two = 2.0; volatile float third = 1.0f / 3;
    char b[64];
    snprintf(b, sizeof b, "%.12f %.6f %.6f", sqrt(two), sin(two), (double)third);
    CHECK("floating point formatting", !strcmp(b, "1.414213562373 0.909297 0.333333"));
    u8 key[16] = {0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c}, in[16] = {0x6b,0xc1,0xbe,0xe2,0x2e,0x40,0x9f,0x96,0xe9,0x3d,0x7e,0x11,0x73,0x93,0x17,0x2a}, out[32];
    const u8 want[16] = {0x3a,0xd7,0x7b,0xb4,0x0d,0x7a,0x36,0x60,0xa8,0x9e,0xca,0xf3,0x24,0x66,0xef,0x97};
    Aes128Context c; aes128ContextCreate(&c, key, true); aes128EncryptBlock(&c, out, in);
    CHECK("AES instructions", !memcmp(out, want, 16));
    const u8 sha[8] = {0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea};
    sha256CalculateHash(out, "abc", 3);
    CHECK("SHA-256 instructions", !memcmp(out, sha, 8));
    CHECK("CRC32 instructions", crc32Calculate("123456789", 9) == 0xcbf43926);
    void* p = malloc(100 << 20);
    if (p) memset(p, 1, 100 << 20);
    CHECK("large allocation", p); free(p);
    CHECK("clock is set", time(NULL) > 1700000000);
    CHECK("applet has focus", appletGetFocusState() == AppletFocusState_InFocus);
    CHECK("unknown service fails cleanly", R_FAILED(smGetService(&(Service){0}, "nosuch")));
}
static void audio(void) {
    static AudioOutBuffer buf[2]; AudioOutBuffer* rel = NULL; u32 n; int done = 0;
    CHECK("audio opens", R_SUCCEEDED(audoutInitialize()) && R_SUCCEEDED(audoutStartAudioOut()));
    for (int i = 0; i < 2; i++) {
        s16* s = memalign(0x1000, 0x2000);
        for (int k = 0; k < 4096; k++) s[k] = (s16)(k + 1);
        buf[i] = (AudioOutBuffer){.buffer = s, .buffer_size = 0x2000, .data_size = 0x2000};
        audoutAppendAudioOutBuffer(&buf[i]);
    }
    u64 t = armGetSystemTick();
    while (done < 2 && R_SUCCEEDED(audoutWaitPlayFinish(&rel, &n, 1000000000)) && n) done += n;
    u64 ms = armTicksToNs(armGetSystemTick() - t) / 1000000;
    CHECK("audio plays in real time", done == 2 && ms >= 75 && ms < 500);
    audoutStopAudioOut(); audoutExit();
}
// The host's microphone hears a 440 Hz tone at a quarter of full strength.
static void microphone(void) {
    static AudioInBuffer buf[2]; AudioInBuffer* rel = NULL; u32 n = 0; bool has = false;
    CHECK("microphone opens", R_SUCCEEDED(audinInitialize()) && audinGetSampleRate() == 48000 && audinGetChannelCount() == 2 && R_SUCCEEDED(audinStartAudioIn()));
    for (int i = 0; i < 2; i++) {
        buf[i] = (AudioInBuffer){.buffer = memalign(0x1000, 0x6000), .buffer_size = 0x6000, .data_size = 19200};      // a tenth of a second
        audinAppendAudioInBuffer(&buf[i]);
    }
    CHECK("microphone buffer waits", R_SUCCEEDED(audinContainsAudioInBuffer(&buf[1], &has)) && has);
    u64 t = armGetSystemTick();
    int done = 0, rises = 0, peak = 0; bool same = true;
    while (done < 2 && R_SUCCEEDED(audinWaitCaptureFinish(&rel, &n, 1000000000)) && n) {
        done += n;
        s16* s = rel->buffer;
        if (rel == &buf[1]) for (int i = 0; i < 4800; i++) { same &= s[i * 2] == s[i * 2 + 1]; if (i && s[i * 2 - 2] < 0 && s[i * 2] >= 0) rises++; if (s[i * 2] > peak) peak = s[i * 2]; }
    }
    u64 ms = armTicksToNs(armGetSystemTick() - t) / 1000000;
    CHECK("microphone records in real time", done == 2 && ms >= 180 && ms < 700);
    CHECK("microphone hears the tone", same && peak > 7900 && peak <= 8000 && rises >= 42 && rises <= 46);
    audinStopAudioIn(); audinExit();
}
// The host always gives the same answer; refuse it once to see it asked again.
static int text_checks;
static SwkbdTextCheckResult check_text(char* s, size_t n) {
    return text_checks++ ? SwkbdTextCheckResult_OK : (strncpy(s, "try again", n), SwkbdTextCheckResult_Bad);
}
static void system_services(void) {
    AccountUid uid; AccountProfile profile; AccountProfileBase base; AccountUserData data; s32 users = 0; u32 size = 0;
    static u8 image[0x20000];
    CHECK("user account", R_SUCCEEDED(accountInitialize(AccountServiceType_Application)) && R_SUCCEEDED(accountGetUserCount(&users)) && users == 1 && R_SUCCEEDED(accountGetPreselectedUser(&uid)));
    CHECK("user profile", R_SUCCEEDED(accountGetProfile(&profile, uid)) && R_SUCCEEDED(accountProfileGet(&profile, &data, &base)) && !strcmp(base.nickname, "Player"));
    CHECK("user picture", R_SUCCEEDED(accountProfileLoadImage(&profile, image, sizeof image, &size)) && size > 100 && image[0] == 0xff && image[1] == 0xd8);
    accountProfileClose(&profile);
    AccountUid picked = {0}; PselUserSelectionSettings pick = {0};
    CHECK("user picker", R_SUCCEEDED(pselShowUserSelector(&picked, &pick)) && !memcmp(&picked, &uid, sizeof uid));
    accountExit();
    u32 percent = 0;
    CHECK("battery", R_SUCCEEDED(psmInitialize()) && R_SUCCEEDED(psmGetBatteryChargePercentage(&percent)) && percent == 100);
    psmExit();
    PlFontData fonts[PlSharedFontType_Total]; s32 n = 0;
    CHECK("system font", R_SUCCEEDED(plInitialize(PlServiceType_User)) && R_SUCCEEDED(plGetSharedFont(0, fonts, PlSharedFontType_Total, &n)) && n == PlSharedFontType_Total && !memcmp(fonts[0].address, "\0\1\0\0", 4));
    plExit();
    NifmInternetConnectionType type; u32 strength, ip = 0; NifmInternetConnectionStatus status;
    CHECK("network state", R_SUCCEEDED(nifmInitialize(NifmServiceType_User)) && R_SUCCEEDED(nifmGetInternetConnectionStatus(&type, &strength, &status)) == (R_SUCCEEDED(nifmGetCurrentIpAddress(&ip)) && ip));
    nifmExit();
    SwkbdConfig k; char text[64] = "";
    swkbdCreate(&k, 0); swkbdConfigMakePresetDefault(&k); swkbdConfigSetHeaderText(&k, "Title"); swkbdConfigSetInitialText(&k, "before"); swkbdConfigSetTextCheckCallback(&k, check_text);
    CHECK("keyboard", R_SUCCEEDED(swkbdShow(&k, text, sizeof text)) && !strcmp(text, "gr\u00fc\u00df dich"));
    CHECK("keyboard text check", text_checks == 2);
    swkbdClose(&k);
}
static void motion(void) {
    HidSixAxisSensorHandle six; HidSixAxisSensorState a = {0}, b = {0};
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    hidGetSixAxisSensorHandles(&six, 1, HidNpadIdType_Handheld, HidNpadStyleTag_NpadHandheld);
    CHECK("motion sensor starts", R_SUCCEEDED(hidStartSixAxisSensor(six)));
    svcSleepThread(50000000);
    hidGetSixAxisSensorStates(six, &a, 1);
    svcSleepThread(1000000000);
    hidGetSixAxisSensorStates(six, &b, 1);
    CHECK("motion readings", (b.attributes & 1) && b.acceleration.z == -1 && b.angular_velocity.z == 0.25f && b.sampling_number > a.sampling_number);
    // A quarter turn a second about z: the angle between the old and new x axis must match the reported angle.
    float turned = b.angle.z - a.angle.z, dot = 0;
    for (int i = 0; i < 3; i++) dot += a.direction.direction[0][i] * b.direction.direction[0][i];
    CHECK("orientation follows the rotation", turned > 0.2f && turned < 0.4f && fabsf(dot - cosf(turned * 6.2831853f)) < 0.01f);
    HidVibrationDeviceHandle vib[2]; HidVibrationValue v[2] = {{0.5f, 160, 0.25f, 320}, {0.125f, 160, 0.75f, 320}}, got = {0};
    CHECK("rumble", R_SUCCEEDED(hidInitializeVibrationDevices(vib, 2, HidNpadIdType_Handheld, HidNpadStyleTag_NpadHandheld)) && R_SUCCEEDED(hidSendVibrationValues(vib, v, 2)) && R_SUCCEEDED(hidGetActualVibrationValue(vib[1], &got)) && got.amp_high == 0.75f);
    svcSleepThread(100000000);
}
enum { TRANSFER = 1 << 20 };
static u16 port;
static int listener;
static bool echoed;
static void echo_server(void* arg) {
    struct sockaddr_in from; socklen_t n = sizeof from; char b[4];
    int s = accept(listener, (struct sockaddr*)&from, &n);
    // Two halves sent apart must arrive as one whole when everything is asked for.
    bool ok = s >= 0 && from.sin_addr.s_addr == htonl(INADDR_LOOPBACK) && recv(s, b, 4, MSG_WAITALL) == 4 && !memcmp(b, "ping", 4);
    svcSleepThread(50000000);
    ok &= send(s, "pong", 4, 0) == 4;
    u8* d = malloc(TRANSFER);
    ok &= recv(s, d, TRANSFER, MSG_WAITALL) == TRANSFER && send(s, d, TRANSFER, 0) == TRANSFER;
    ok &= recv(s, b, 4, 0) == 0;                // the other side closed
    free(d); close(s); echoed = ok;
}
static u64 ms_since(u64 t) { return armTicksToNs(armGetSystemTick() - t) / 1000000; }
static void network(void) {
    CHECK("sockets start", R_SUCCEEDED(socketInitializeDefault()));
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)}; socklen_t n = sizeof a; char b[8] = {0};
    listener = socket(AF_INET, SOCK_STREAM, 0);
    CHECK("listen", listener >= 0 && !bind(listener, (struct sockaddr*)&a, sizeof a) && !listen(listener, 4) && !getsockname(listener, (struct sockaddr*)&a, &n) && a.sin_port);
    if (listener < 0) { socketExit(); return; }  // no network allowed
    port = a.sin_port;
    Thread t; threadCreate(&t, echo_server, NULL, NULL, 0x10000, 0x2c, -2); threadStart(&t);
    int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    CHECK("connect", !connect(s, (struct sockaddr*)&a, sizeof a) && !setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one));
    send(s, "pi", 2, 0); svcSleepThread(30000000); send(s, "ng", 2, 0);
    struct pollfd p = {s, POLLIN, 0};
    CHECK("poll waits for data", poll(&p, 1, 2000) == 1 && (p.revents & POLLIN) && recv(s, b, 8, 0) == 4 && !memcmp(b, "pong", 4));
    u64 start = armGetSystemTick();
    CHECK("poll times out", poll(&p, 1, 60) == 0 && ms_since(start) >= 59 && ms_since(start) < 1000);
    fd_set set; FD_ZERO(&set); FD_SET(s, &set); struct timeval tv = {0, 60000};
    start = armGetSystemTick();
    CHECK("select times out", select(s + 1, &set, NULL, NULL, &tv) == 0 && ms_since(start) >= 59 && ms_since(start) < 1000 && !FD_ISSET(s, &set));
    FD_SET(s, &set);
    CHECK("select sees a writable socket", select(s + 1, NULL, &set, NULL, NULL) == 1 && FD_ISSET(s, &set));
    CHECK("receive timeout", !setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv) && recv(s, b, 1, 0) == -1 && errno == EAGAIN);
    tv.tv_usec = 0; setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    fcntl(s, F_SETFL, O_NONBLOCK);
    CHECK("non-blocking receive", (fcntl(s, F_GETFL, 0) & O_NONBLOCK) && recv(s, b, 1, 0) == -1 && errno == EAGAIN);
    fcntl(s, F_SETFL, 0);
    u8* d = malloc(TRANSFER); u8* r = calloc(1, TRANSFER);
    for (int i = 0; i < TRANSFER; i++) d[i] = (u8)(i * 7 + (i >> 9));
    CHECK("large transfer both ways", send(s, d, TRANSFER, 0) == TRANSFER && recv(s, r, TRANSFER, MSG_WAITALL) == TRANSFER && !memcmp(d, r, TRANSFER));
    free(d); free(r); close(s); threadWaitForExit(&t); threadClose(&t);
    CHECK("server saw everything", echoed);
    close(listener);
    s = socket(AF_INET, SOCK_STREAM, 0);
    CHECK("refused connection", connect(s, (struct sockaddr*)&a, sizeof a) == -1 && errno == ECONNREFUSED);
    close(s);
    int u1 = socket(AF_INET, SOCK_DGRAM, 0), u2 = socket(AF_INET, SOCK_DGRAM, 0); struct sockaddr_in to = a, from; to.sin_port = 0; n = sizeof to;
    bind(u1, (struct sockaddr*)&to, sizeof to); getsockname(u1, (struct sockaddr*)&to, &n); n = sizeof from;
    CHECK("datagrams", sendto(u2, "hello", 5, 0, (struct sockaddr*)&to, sizeof to) == 5 && recvfrom(u1, b, 8, 0, (struct sockaddr*)&from, &n) == 5 && !memcmp(b, "hello", 5) && from.sin_addr.s_addr == to.sin_addr.s_addr);
    close(u1); close(u2);
    struct addrinfo hint = {.ai_family = AF_INET, .ai_socktype = SOCK_STREAM}, *list = NULL;
    CHECK("name lookup", !getaddrinfo("localhost", "8080", &hint, &list) && ((struct sockaddr_in*)list->ai_addr)->sin_addr.s_addr == htonl(INADDR_LOOPBACK) && ((struct sockaddr_in*)list->ai_addr)->sin_port == htons(8080));
    if (list) freeaddrinfo(list);
    struct hostent* h = gethostbyname("localhost");
    CHECK("older name lookup", h && *(u32*)h->h_addr_list[0] == htonl(INADDR_LOOPBACK));
    hint.ai_flags = AI_NUMERICHOST;
    CHECK("failed lookup", getaddrinfo("not a name", NULL, &hint, &list) == EAI_NONAME);
    char host[64], serv[16];
    CHECK("address to text", !getnameinfo((struct sockaddr*)&a, sizeof a, host, sizeof host, serv, sizeof serv, NI_NUMERICHOST | NI_NUMERICSERV) && !strcmp(host, "127.0.0.1") && atoi(serv) == ntohs(port));
    socketExit();
}
enum { SECURE_TRANSFER = 100000 };
static char authority[8192];
static size_t authority_size;
/// Connects and shakes hands; the result is the handshake's.
static Result secure_connect(int port, bool trust, bool blocking, SslContext* x, SslConnection* c, int* s, u32* certificates) {
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK), .sin_port = htons(port)};
    static u8 chain[0x4000]; u32 size = 0; Result rc = sslCreateContext(x, SslVersion_Auto);
    if (R_SUCCEEDED(rc) && trust) rc = sslContextImportServerPki(x, authority, authority_size, SslCertificateFormat_Pem, NULL);
    if (R_SUCCEEDED(rc)) rc = sslContextCreateConnection(x, c);
    *s = socket(AF_INET, SOCK_STREAM, 0);
    if (R_FAILED(rc) || connect(*s, (struct sockaddr*)&a, sizeof a)) return R_FAILED(rc) ? rc : 1;
    sslConnectionSetOption(c, SslOptionType_DoNotCloseSocket, true);
    if (socketSslConnectionSetSocketDescriptor(c, *s) != -1 || errno != ENOENT) return 2;
    static const u8 alpn[] = "\x02h2\x08http/1.1";
    sslConnectionSetHostName(c, "localhost", 9); sslConnectionSetOption(c, SslOptionType_GetServerCertChain, true);
    sslConnectionSetOption(c, SslOptionType_EnableAlpn, true); sslConnectionSetNextAlpnProto(c, alpn, sizeof alpn - 1);
    sslConnectionSetVerifyOption(c, SslVerifyOption_PeerCa | SslVerifyOption_HostName | SslVerifyOption_DateCheck);
    sslConnectionSetIoMode(c, blocking ? SslIoMode_Blocking : SslIoMode_NonBlocking);
    for (int i = 0; i < 5000; i++) {
        rc = sslConnectionDoHandshake(c, &size, certificates, chain, sizeof chain);
        if (R_VALUE(rc) != MAKERESULT(123, 204)) break;
        svcSleepThread(1000000);
    }
    void* cert; u32 cert_size;
    if (R_SUCCEEDED(rc) && R_FAILED(sslConnectionGetServerCertDetail(chain, size, 0, &cert, &cert_size))) return 3;
    return rc;
}
static void secure_close(SslContext* x, SslConnection* c, int s) { sslConnectionClose(c); sslContextClose(x); close(s); }
static void secure(void) {
    int port[4], s; SslContext x; SslConnection c; u32 n = 0; char proto[16] = {0}; SslAlpnProtoState state; SslCipherInfo cipher;
    FILE* f = fopen("sdmc:/tls.txt", "r");
    if (!f) return;                             // no server to talk to
    bool ok = fscanf(f, "%d %d %d %d", port, port + 1, port + 2, port + 3) == 4; fclose(f);
    f = fopen("sdmc:/ca.pem", "r"); authority_size = f ? fread(authority, 1, sizeof authority, f) : 0; if (f) fclose(f);
    socketInitializeDefault();
    CHECK("secure connections start", ok && authority_size && R_SUCCEEDED(sslInitialize(3)));
    u8* d = malloc(SECURE_TRANSFER); u8* r = malloc(SECURE_TRANSFER);
    for (int i = 0; i < SECURE_TRANSFER; i++) d[i] = (u8)(i * 11 + (i >> 8));
    for (int v = 0; v < 2; v++) {               // 1.3 without waiting, 1.2 waiting
        CHECK(v ? "secure connection 1.2" : "secure connection 1.3", R_SUCCEEDED(secure_connect(port[v], true, v, &x, &c, &s, &n)) && n == 1);
        CHECK("agreed protocol", R_SUCCEEDED(sslConnectionGetNextAlpnProto(&c, &state, &n, (u8*)proto, 15)) && n == 8 && !strcmp(proto, "http/1.1") && state == SslAlpnProtoState_Negotiated);
        CHECK("cipher details", R_SUCCEEDED(sslConnectionGetCipherInfo(&c, &cipher)) && strstr(cipher.protocol_version, v ? "1.2" : "1.3"));
        u32 sent = 0, got = 0, peeked = 0, ev = 0; Result rc; u8 first = 0; bool same;
        while (sent < SECURE_TRANSFER) { rc = sslConnectionWrite(&c, d + sent, SECURE_TRANSFER - sent, &n); if (R_SUCCEEDED(rc)) sent += n; else if (R_VALUE(rc) == MAKERESULT(123, 204)) svcSleepThread(1000000); else break; }
        same = R_SUCCEEDED(sslConnectionPoll(&c, SslPollEvent_Read, &ev, 5000)) && ev == SslPollEvent_Read;
        while (R_VALUE(rc = sslConnectionPeek(&c, &first, 1, &peeked)) == MAKERESULT(123, 204)) svcSleepThread(1000000);
        same &= peeked == 1 && first == d[0];
        while (got < SECURE_TRANSFER) { rc = sslConnectionRead(&c, r + got, SECURE_TRANSFER - got, &n); if (R_SUCCEEDED(rc) && n) got += n; else if (R_VALUE(rc) == MAKERESULT(123, 204)) svcSleepThread(1000000); else break; }
        CHECK("secure transfer both ways", same && got == SECURE_TRANSFER && !memcmp(d, r, SECURE_TRANSFER));
        while (R_VALUE(rc = sslConnectionRead(&c, r, 1, &n)) == MAKERESULT(123, 204)) svcSleepThread(1000000);
        CHECK("secure end", R_SUCCEEDED(rc) && !n);
        secure_close(&x, &c, s);
    }
    free(d); free(r);
    CHECK("unknown authority refused", R_VALUE(secure_connect(port[0], false, true, &x, &c, &s, &n)) == MAKERESULT(123, 207) && R_FAILED(sslConnectionGetVerifyCertError(&c))); secure_close(&x, &c, s);
    CHECK("expired certificate refused", R_VALUE(secure_connect(port[2], true, true, &x, &c, &s, &n)) == MAKERESULT(123, 207)); secure_close(&x, &c, s);
    CHECK("wrong name refused", R_VALUE(secure_connect(port[3], true, true, &x, &c, &s, &n)) == MAKERESULT(123, 207)); secure_close(&x, &c, s);
    u32 all = (u32)SslCaCertificateId_All, size = 0, total = 0; Result rc = sslGetCertificateBufSize(&all, 1, &size); SslBuiltInCertificateInfo* list = malloc(size + 1);
    CHECK("trusted authorities", R_SUCCEEDED(rc) && R_SUCCEEDED(sslGetCertificates(list, size, &all, 1, &total)) && total > 50 && list[0].cert_data[0] == 0x30);
    free(list); sslExit(); socketExit();
}
/// Encodes a second of tones here and has the console decode it. The check value proves the packets were understood exactly.
static bool opus_roundtrip(HwopusDecoder* d, OpusMSEncoder* e, int channels) {
    enum { FRAME = 960, COUNT = 50 };
    static s16 in[FRAME * 6], out[FRAME * 6]; static u8 packet[8 + 8000]; double signal[6] = {0}, energy[6] = {0}; bool ok = true;
    for (int f = 0; f < COUNT; f++) {
        for (int i = 0; i < FRAME; i++) for (int c = 0; c < channels; c++) in[i * channels + c] = (s16)(9000 * sin((f * FRAME + i) * (c == 5 ? 0.008 : 0.02 * (c + 1)))   /* the sixth channel is for bass */);
        int n = opus_multistream_encode(e, in, FRAME, packet + 8, sizeof packet - 8); u32 range = 0;
        opus_multistream_encoder_ctl(e, OPUS_GET_FINAL_RANGE(&range));
        HwopusHeader h = {__builtin_bswap32(n), __builtin_bswap32(range)}; memcpy(packet, &h, 8);
        s32 used = 0, samples = 0;
        ok &= n > 0 && R_SUCCEEDED(hwopusDecodeInterleaved(d, &used, &samples, packet, n + 8, out, sizeof out)) && used == n + 8 && samples == FRAME;
        if (f > 5) for (int i = 0; i < FRAME * channels; i++) { signal[i % channels] += (double)in[i] * in[i]; energy[i % channels] += (double)out[i] * out[i]; }
    }
    // A packet cut short or with a wrong check value is refused.
    s32 used, samples; packet[7] ^= 1;
    ok &= R_FAILED(hwopusDecodeInterleaved(d, &used, &samples, packet, sizeof packet, out, sizeof out)) && R_FAILED(hwopusDecodeInterleaved(d, &used, &samples, packet, 10, out, sizeof out));
    for (int c = 0; c < channels; c++) {
        double kept = energy[c] / signal[c];
        if (kept < 0.9 || kept > 1.1) { char t[64]; snprintf(t, sizeof t, "opus channel %d keeps %d%%", c, (int)(kept * 100)); say(t); }
        ok &= kept > 0.9 && kept < 1.1;
    }
    return ok;
}
static void opus(void) {
    HwopusDecoder d = {0}, m = {0}; u8 stereo[2] = {0, 1}, map[6]; int err, streams, coupled;
    OpusMSEncoder* e = opus_multistream_encoder_create(48000, 2, 1, 1, stereo, OPUS_APPLICATION_AUDIO, &err);
    CHECK("opus stereo", e && R_SUCCEEDED(hwopusDecoderInitialize(&d, 48000, 2)) && opus_roundtrip(&d, e, 2));
    hwopusDecoderExit(&d); if (e) opus_multistream_encoder_destroy(e);
    e = opus_multistream_surround_encoder_create(48000, 6, 1, &streams, &coupled, map, OPUS_APPLICATION_AUDIO, &err);
    CHECK("opus surround", e && R_SUCCEEDED(hwopusDecoderMultistreamInitialize(&m, 48000, 6, streams, coupled, map)) && opus_roundtrip(&m, e, 6));
    hwopusDecoderExit(&m); if (e) opus_multistream_encoder_destroy(e);
    HwopusDecoder bad = {0};
    CHECK("opus bad settings", R_FAILED(hwopusDecoderInitialize(&bad, 44100, 2)) && R_FAILED(hwopusDecoderInitialize(&bad, 48000, 3)));
}
int main(int argc, char** argv) {
    CHECK("argv", argc == 1 && !strcmp(argv[0], "sdmc:/program.nro"));
    threads(); files(); misc(); audio(); microphone(); system_services(); motion(); network(); secure(); opus();
    say("DONE failures=%d", failures);
    return 0;
}
