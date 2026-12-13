// Minimal read-only probe: can uid shell open the ADSP/cDSP device nodes?
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
int main(void) {
    const char *nodes[] = {"/dev/adsprpc-smd", "/dev/subsys_cdsp", "/dev/subsys_adsp"};
    for (unsigned i = 0; i < 3; i++) {
        errno = 0;
        int fd = open(nodes[i], O_RDWR);
        if (fd >= 0) {
            printf("%s: OPEN_OK (fd=%d)\n", nodes[i], fd);
            close(fd);
        } else {
            printf("%s: OPEN_FAIL errno=%d (%s)\n", nodes[i], errno, strerror(errno));
        }
        errno = 0;
        fd = open(nodes[i], O_RDONLY);
        if (fd >= 0) { printf("%s: RDONLY_OK\n", nodes[i]); close(fd); }
        else printf("%s: RDONLY_FAIL errno=%d (%s)\n", nodes[i], errno, strerror(errno));
    }
    return 0;
}
