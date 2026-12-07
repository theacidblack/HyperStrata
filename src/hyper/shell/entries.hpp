// The four engine entry points, one per arch namespace. Each is defined by the
// generated unity wrapper in this directory. The shell includes no engine header, so
// it cannot see an arch's internals.
#pragma once

int hs_qwen35_entry(int argc, char** argv);
int hs_flint_entry(int argc, char** argv);
int hs_inkling2_entry(int argc, char** argv);
int hs_qwen4_entry(int argc, char** argv);
