BPF_CLANG ?= clang
BPF_LLVM_STRIP ?= llvm-strip
# -z noexecstack: the embedded BPF blob object has no .note.GNU-stack section,
# which otherwise makes the linker mark the stack executable.
LDFLAGS = -lbpf -Wl,-z,noexecstack
CC ?= gcc
CFLAGS ?= -O2 -g -Wall

# Location of the kernel headers. Override if your headers live elsewhere.
KDIR ?= /lib/modules/$(shell uname -r)/build
KERN_HEADERS = -I$(KDIR)/arch/x86/include/generated/uapi \
               -I$(KDIR)/arch/x86/include/uapi

# When cross-compiling to the BPF target, clang does not automatically add the
# host multiarch include directory, so <asm/types.h> (pulled in by <linux/bpf.h>)
# cannot be found. Add it explicitly; this is where linux-libc-dev installs it.
MULTIARCH := $(shell $(CC) -print-multiarch 2>/dev/null)
ifneq ($(MULTIARCH),)
KERN_HEADERS += -I/usr/include/$(MULTIARCH)
endif

BPF_SRC = kerinferencel.bpf.c
BPF_OBJ = kerinferencel.bpf.o
BPF_BIN = kerinferencel.bpf.bin.o
LOADER_SRC = loader.c
LOADER_OBJ = loader

.PHONY: all clean

all: $(BPF_BIN) $(LOADER_OBJ)

# Build eBPF Object
$(BPF_OBJ): $(BPF_SRC)
	$(BPF_CLANG) $(KERN_HEADERS) -O2 -g -target bpf -c $< -o $@
	$(BPF_LLVM_STRIP) -g $@

# Embed bytecode into ELF object
$(BPF_BIN): $(BPF_OBJ)
	ld -r -b binary $< -o $@

# Pull in the BPF_BIN object
$(LOADER_OBJ): $(BPF_BIN) $(LOADER_SRC) 
	$(CC) $(CFLAGS) -o $@ $(BPF_BIN) $(LOADER_SRC) $(LDFLAGS)
    
clean:
	rm -f $(BPF_OBJ) $(BPF_BIN) $(LOADER_OBJ)

