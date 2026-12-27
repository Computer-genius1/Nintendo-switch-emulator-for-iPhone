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
    NifmInternetConnectionType type; u32 strength; NifmInternetConnectionStatus status;
    CHECK("no network", R_SUCCEEDED(nifmInitialize(NifmServiceType_User)) && R_FAILED(nifmGetInternetConnectionStatus(&type, &strength, &status)));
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
int main(int argc, char** argv) {
    CHECK("argv", argc == 1 && !strcmp(argv[0], "sdmc:/program.nro"));
    threads(); files(); misc(); audio(); system_services(); motion();
    say("DONE failures=%d", failures);
    return 0;
}
