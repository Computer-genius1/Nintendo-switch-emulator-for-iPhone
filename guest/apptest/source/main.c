// Runs from a package: checks what only packaged programs have. Prints one line per check.
#include <switch.h>
#include <malloc.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

static int failures;
static void check(const char* what, bool ok) {
    char s[160];
    int n = snprintf(s, sizeof s, "%s %s", ok ? "PASS" : "FAIL", what);
    svcOutputDebugString(s, n);
    failures += !ok;
}
static u64 info(u32 id, Handle h) { u64 v = 0; return R_SUCCEEDED(svcGetInfo(&v, id, h, 0)) ? v : ~0ull; }

// ---- Threads ----
static volatile u64 spins, order[2]; static volatile u32 turn, stop;
static void spin(void* a) { __asm__ volatile("mov x19, %0" :: "r"(0x1234567800abcdefull) : "x19"); while (!stop) spins++; }
static void note(void* a) { order[turn++] = (u64)a; }
static void threads(void) {
    Thread t; ThreadContext c;
    threadCreate(&t, spin, NULL, NULL, 0x4000, 0x2c, 1); threadStart(&t);
    while (!spins) svcSleepThread(1000000);
    check("a thread can be suspended", R_SUCCEEDED(svcSetThreadActivity(t.handle, ThreadActivity_Paused)));
    u64 was = spins; svcSleepThread(30000000);
    check("a suspended thread stands still", spins == was);
    check("its registers can be read", R_SUCCEEDED(svcGetThreadContext3(&c, t.handle)) && c.cpu_gprs[19].x == 0x1234567800abcdefull && c.sp >= (u64)t.stack_mirror && c.sp <= (u64)t.stack_mirror + t.stack_sz);
    check("it resumes", R_SUCCEEDED(svcSetThreadActivity(t.handle, ThreadActivity_Runnable)));
    svcSleepThread(30000000);
    check("and runs on", spins != was);
    check("registers of a running thread are refused", R_FAILED(svcGetThreadContext3(&c, t.handle)));
    stop = 1; threadWaitForExit(&t); threadClose(&t);
    // On one core the more urgent thread goes first, whichever was started first.
    Thread lo, hi;
    threadCreate(&lo, note, (void*)1, NULL, 0x4000, 0x30, 0); threadCreate(&hi, note, (void*)2, NULL, 0x4000, 0x2d, 0);
    threadStart(&lo); threadStart(&hi);
    threadWaitForExit(&lo); threadWaitForExit(&hi); threadClose(&lo); threadClose(&hi);
    check("urgent threads go first", order[0] == 2 && order[1] == 1);
}

// ---- Memory ----
static void memory(void) {
    Handle p = CUR_PROCESS_HANDLE;
    check("the program id comes from the description", info(InfoType_ProgramId, p) == 0x0100123400002000ull);
    check("table memory comes from the description", info(InfoType_SystemResourceSizeTotal, p) == 0x01000000);
    check("there is as much memory as on the console", info(InfoType_TotalMemorySize, p) == 0xcd400000);
    u64 base = info(InfoType_AliasRegionAddress, p);
    void* a = (void*)(base + 0x10000000);
    svcSetHeapSize(&(void*){0}, 0x20000000);       // libnx took everything at start
    check("memory can be mapped by address", R_SUCCEEDED(svcMapPhysicalMemory(a, 0x400000)));
    memset(a, 0x5a, 0x400000);
    check("mapping it again keeps its contents", R_SUCCEEDED(svcMapPhysicalMemory(a, 0x600000)) && ((u8*)a)[0x3fffff] == 0x5a && ((u8*)a)[0x400000] == 0);
    MemoryInfo mi; u32 pi; svcQueryMemory(&mi, &pi, (u64)a);
    check("it is ordinary memory", mi.type == MemType_Heap && mi.perm == Perm_Rw && mi.addr == (u64)a && mi.size == 0x600000);
    check("it can be unmapped", R_SUCCEEDED(svcUnmapPhysicalMemory(a, 0x600000)));
    svcMapPhysicalMemory(a, 0x1000); check("and comes back empty", *(u8*)a == 0); svcUnmapPhysicalMemory(a, 0x1000);
    check("outside the region it is refused", R_FAILED(svcMapPhysicalMemory((void*)0x1000000, 0x1000)));
}

// ---- Files ----
static void files(void) {
    char s[64] = {0};
    check("assets mount", R_SUCCEEDED(romfsInit()));
    FILE* f = fopen("romfs:/data/hello.txt", "r");
    check("an asset reads back", f && fgets(s, sizeof s, f) && !strcmp(s, "hello from the package\n"));
    if (f) fclose(f);
    f = fopen("romfs:/data/big.bin", "rb");
    static u8 big[300000]; bool ok = f && fread(big, 1, sizeof big, f) == sizeof big;
    for (u32 i = 0; ok && i < sizeof big; i++) ok = big[i] == (u8)(i * 7 + (i >> 8));
    check("a large asset reads back", ok);
    if (f) fclose(f);
    romfsExit();

    AccountUid uid; s32 n = 0;
    accountInitialize(AccountServiceType_Application); accountListAllUsers(&uid, 1, &n);
    check("save data mounts", n == 1 && R_SUCCEEDED(fsdevMountSaveData("save", 0x0100123400002000ull, uid)));
    int runs = 0;
    if ((f = fopen("save:/runs", "rb"))) { fread(&runs, 4, 1, f); fclose(f); }
    runs++;
    f = fopen("save:/runs", "wb"); ok = f && fwrite(&runs, 4, 1, f) == 1; if (f) fclose(f);
    check("save data writes", ok && R_SUCCEEDED(fsdevCommitDevice("save")));
    check("the SD card is not in the save", (f = fopen("save:/program.nro", "rb")) == NULL);
    fsdevUnmountDevice("save");
    check("another program's save is out of reach", R_FAILED(fsdevMountSaveData("other", 0x0100123400003000ull, uid)));
    int len = snprintf(s, sizeof s, "RUNS %d", runs); svcOutputDebugString(s, len);
    accountExit();
}

// ---- Services ----
static u32 out32(Service* s, u32 cmd) { u32 v = ~0u; return R_SUCCEEDED(serviceDispatchOut(s, cmd, v)) ? v : ~0u; }
static void services(void) {
    Service lm, log, s, o;
    check("log service opens", R_SUCCEEDED(smGetService(&lm, "lm")) && R_SUCCEEDED(serviceDispatch(&lm, 0, .out_num_objects = 1, .out_objects = &log)));
    u8 packet[0x18 + 2 + 11] = {0}; packet[0x10] = 3; packet[0x18] = 2; packet[0x19] = 11; memcpy(packet + 0x1a, "log arrives", 11);
    check("log takes a message", R_SUCCEEDED(serviceDispatch(&log, 0, .buffer_attrs = {SfBufferAttr_In | SfBufferAttr_HipcAutoSelect}, .buffers = {{packet, sizeof packet}})));
    serviceClose(&log); serviceClose(&lm);
    check("no extra content", R_SUCCEEDED(smGetService(&s, "aoc:u")) && out32(&s, 2) == 0); serviceClose(&s);
    bool restricted = true;
    check("no parental controls", R_SUCCEEDED(pctlInitialize()) && R_SUCCEEDED(pctlIsRestrictionEnabled(&restricted)) && !restricted); pctlExit();
    s32 devices = -1; NfcDeviceHandle dev;
    check("no figure reader", R_SUCCEEDED(nfpInitialize(NfpServiceType_User)) && (R_FAILED(nfpListDevices(&devices, &dev, 1)) || devices == 0)); nfpExit();
    check("friends service opens", R_SUCCEEDED(smGetService(&s, "friend:u")) && R_SUCCEEDED(serviceDispatch(&s, 0, .out_num_objects = 1, .out_objects = &o))); serviceClose(&o); serviceClose(&s);
    check("report service opens", R_SUCCEEDED(smGetService(&s, "prepo:u")) && R_SUCCEEDED(serviceDispatch(&s, 10101))); serviceClose(&s);
    // The same request through a buffer of our own instead of the thread's.
    static u8 msg[0x1000] __attribute__((aligned(0x1000)));
    u32* tls = armGetTls(); u32 saved[64]; memcpy(saved, tls, sizeof saved);
    smGetService(&s, "aoc:u");
    memcpy(saved, tls, sizeof saved); serviceMakeRequest(&s, 2, 0, 0, false, (SfBufferAttrs){0}, NULL, 0, NULL, 0, NULL); memcpy(msg, tls, 0x100); memcpy(tls, saved, sizeof saved);
    Result rc = svcSendSyncRequestWithUserBuffer(msg, sizeof msg, s.session);
    check("requests work from any buffer", R_SUCCEEDED(rc) && memmem(msg, 0x100, "SFCO", 4)); serviceClose(&s);
    char ver[0x10] = {0};
    check("the version comes from the package", R_SUCCEEDED(appletGetDisplayVersion(ver)) && !strcmp(ver, "4.5.6"));
}

int main(void) {
    check("starts as an application", appletGetAppletType() == AppletType_Application);
    files(); services(); threads(); memory();
    // The heap is small now, but everything below needs little.
    char s[40]; int n = snprintf(s, sizeof s, "DONE failures=%d", failures); svcOutputDebugString(s, n);
    svcExitProcess();
}
