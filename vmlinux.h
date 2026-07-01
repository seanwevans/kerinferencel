#ifndef __VMLINUX_H__
#define __VMLINUX_H__

/*
 * Minimal, self-contained "vmlinux.h" for this project.
 *
 * A real CO-RE workflow generates this file with
 *   bpftool btf dump file /sys/kernel/btf/vmlinux format c > vmlinux.h
 * which produces every kernel type.  This project only needs a handful of
 * integer typedefs plus the tracepoint context struct, so we define them
 * here directly.  This keeps the BPF program buildable even on systems that
 * do not expose kernel BTF.
 */

#include <linux/types.h>

/*
 * Tracepoint context for raw_syscalls/sys_enter.
 *
 * These layouts mirror the kernel's generated tracepoint structs.  Only the
 * fields required to satisfy the verifier and the program are declared.
 */
struct trace_entry {
  unsigned short type;
  unsigned char flags;
  unsigned char preempt_count;
  int pid;
};

struct trace_event_raw_sys_enter {
  struct trace_entry ent;
  long int id;
  unsigned long args[6];
  char __data[0];
};

#endif /* __VMLINUX_H__ */
