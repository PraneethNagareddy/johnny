/* Johnny Studio.app launcher: embeds the framework Python so the running process belongs to this
   bundle (own Dock icon, pinnable) instead of showing up as a separate "Python" app.
   No args (Finder/Dock launch) -> runs Contents/Resources/boot.py. With args -> behaves as plain python. */
#include <Python.h>
#include <mach-o/dyld.h>
#include <libgen.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc > 1 && strncmp(argv[1], "-psn_", 5) != 0) return Py_BytesMain(argc, argv);
    char exe[PATH_MAX], real[PATH_MAX], boot[PATH_MAX];
    uint32_t n = sizeof exe;
    if (_NSGetExecutablePath(exe, &n) != 0 || !realpath(exe, real)) return 1;
    snprintf(boot, sizeof boot, "%s/../Resources/boot.py", dirname(real));
    char *args[] = {argv[0], "-u", boot, NULL};
    return Py_BytesMain(3, args);
}
