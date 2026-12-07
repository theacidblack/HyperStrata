# arch/inkling2/CMakeLists.txt - the Inkling 2 engine unit.
#
# This folder is built by the parent, not from here. BUILD.txt beside this file is
# the authoritative source list: 22 sources, one path per line, relative to this
# folder. tools/make_unity.py reads BUILD.txt and generates the per-file wrappers
# under src/hyper/shell/gen/inkling2/; the parent compiles the wrappers and adds
# this folder as the only engine include root.
#
# The earlier GLOB-and-exclude target (hyper_inkling2_unit) described the old flat
# tree: root *.cpp and *.cu, with the shared mmq, fattn, kernels and fwht copies
# excluded. The module tree (runtime/, model/, kernels/, platform/, experts/,
# cache/, drafter/, vision/, tests/) no longer matches that description. No parent
# line added the target, so nothing entered the build through it.
