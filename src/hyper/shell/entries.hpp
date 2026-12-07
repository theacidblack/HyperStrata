// The four engine entry points, one per arch namespace. Each is defined by the
// generated unity wrapper in this directory. The shell includes no engine header, so
// it cannot see an arch's internals.
#pragma once

int hyper_qwen35_entry(int argc, char** argv);
int hyper_flint_entry(int argc, char** argv);
int hyper_inkling2_entry(int argc, char** argv);
int hyper_qwen4_entry(int argc, char** argv);
