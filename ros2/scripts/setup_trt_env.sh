#!/usr/bin/env bash
# Prepend PyPI nvidia/*/lib and tensorrt_libs directories to LD_LIBRARY_PATH
# so onnxruntime-gpu TensorrtExecutionProvider finds libnvinfer.so & libcudnn.so.

if [ -n "${CONDA_PREFIX:-}" ]; then
  _SITE_PKGS="${CONDA_PREFIX}/lib/python3.12/site-packages"
  if [ -d "${_SITE_PKGS}" ]; then
    _EXTRA_LIBS=""
    for _dir in "${_SITE_PKGS}"/nvidia/*/lib "${_SITE_PKGS}/tensorrt_libs" "${_SITE_PKGS}/tensorrt"; do
      if [ -d "${_dir}" ]; then
        _EXTRA_LIBS="${_EXTRA_LIBS:+${_EXTRA_LIBS}:}${_dir}"
      fi
    done
    if [ -n "${_EXTRA_LIBS}" ]; then
      export LD_LIBRARY_PATH="${_EXTRA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
  fi
fi
