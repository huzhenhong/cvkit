# imgkit 依赖

本目录保存 `imgkit` 的安装产物，供 `cvkit::image` 编译和运行使用。

- `include/imgkit/`：公开头文件。C 接口是 `c_api.h` / `cuda_c_api.h`。
- `lib/`：`libimgkit_<arch>_st.so`、`libimgkit_<arch>_mt.so`、`libimgkit_cuda.so`

`cvkit::image` 当前链接主机 mt 库。`CVKIT_ENABLE_IMGKIT=ON` 时启用该路径，`CVKIT_IMGKIT_ROOT` 可覆盖本目录。运行时从本目录的 `lib/`、`$ORIGIN` 或系统库目录查找这些动态库。`CVKIT_ENABLE_IMGKIT=OFF` 时线性 `resize` 走 OpenCV。
