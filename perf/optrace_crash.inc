// Crash evidence (GGML_CUDA_CRASH_TRACE=1): unhandled-exception filter that prints the faulting
// module+offset and a module+offset stack walk to stderr before the process dies. Nothing else.
inline LONG WINAPI crash_filter(EXCEPTION_POINTERS * ep) {
    const DWORD code = ep->ExceptionRecord->ExceptionCode;
    const DWORD64 addr = (DWORD64) ep->ExceptionRecord->ExceptionAddress;
    HMODULE mod = nullptr;
    char name[MAX_PATH] = "?";
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCSTR) addr, &mod);
    if (mod) {
        GetModuleFileNameA(mod, name, MAX_PATH);
    }
    const char * base_name = std::strrchr(name, '\\');
    base_name = base_name ? base_name + 1 : name;
    std::fprintf(stderr, "\noptrace: UNHANDLED exception 0x%08lX at %s+0x%llx\n", (unsigned long) code, base_name,
                 (unsigned long long) (mod ? addr - (DWORD64) mod : addr));
    if (code == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2) {
        std::fprintf(stderr, "  access type=%llu target=0x%llx\n",
                     (unsigned long long) ep->ExceptionRecord->ExceptionInformation[0],
                     (unsigned long long) ep->ExceptionRecord->ExceptionInformation[1]);
    }
    HANDLE proc = GetCurrentProcess();
    SymInitializeW(proc, nullptr, TRUE);
    STACKFRAME64 frame = {};
    frame.AddrPC.Offset    = ep->ContextRecord->Rip;    frame.AddrPC.Mode    = AddrModeFlat;
    frame.AddrStack.Offset = ep->ContextRecord->Rsp;    frame.AddrStack.Mode = AddrModeFlat;
    frame.AddrFrame.Offset = ep->ContextRecord->Rbp;    frame.AddrFrame.Mode = AddrModeFlat;
    std::fprintf(stderr, "  stack (module+offset):\n");
    for (int i = 0; i < 40; ++i) {
        if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, GetCurrentThread(), &frame, ep->ContextRecord, nullptr,
                         SymFunctionTableAccess64, SymGetModuleBase64, nullptr) || !frame.AddrPC.Offset) {
            break;
        }
        DWORD64 base = SymGetModuleBase64(proc, frame.AddrPC.Offset);
        char modname[MAX_PATH] = "?";
        if (base) {
            IMAGEHLP_MODULE64 m = {};
            m.SizeOfStruct = sizeof(m);
            if (SymGetModuleInfo64(proc, base, &m) && m.ModuleName) {
                std::strncpy(modname, m.ModuleName, MAX_PATH - 1);
            }
        }
        std::fprintf(stderr, "    #%02d %s+0x%llx\n", i, modname,
                     (unsigned long long) (base ? frame.AddrPC.Offset - base : frame.AddrPC.Offset));
    }
    std::fflush(stderr);
    return EXCEPTION_EXECUTE_HANDLER;
}

inline void install_crash_filter() {
    if (std::getenv("GGML_CUDA_CRASH_TRACE")) {
        SetUnhandledExceptionFilter(crash_filter);
    }
}

