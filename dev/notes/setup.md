# 開発環境

## Dev Container

CUDA対応のコードを開発する場合は、Dev Containerを利用することを推奨。
コマンドパレットから `Dev Containers: Reopen in Container` を選択。

`devcontainer`ディレクトリの`devcontainer.json`、`Dockerfile`に設定例あり。
コンテナ実行環境の違いにより微妙に設定が変わるので注意。

ホスト側の要件 (Docker on Linuxの場合):

- Docker
- NVIDIA Driver
- NVIDIA Container Toolkit

## C++

### フォーマッター

```shell
# CLI
find miso demo -type d -name build -prune -o -type f \
  \( -name "*.cpp" -o -name "*.hpp" -o -name "*.cu" -o -name "*.cuh" \) \
  -print0 | xargs -0 clang-format -i

# VSCode上の設定 (上書き注意)
mkdir -p .vscode && cp -i dev/vscode/settings.json .vscode/settings.json
```

自動フォーマットしたくない範囲は `// clang-format off` と `// clang-format on` で囲む(`off`や`on`の後にスペースが挿入されていると動かないので注意)。

```c++
template <typename Real>
inline Real space_centered_4th(const Array3D<Real> &qq, Real dxyzi, int i, int j,
                               int k, int is, int js, int ks) {
  // clang-format off
  return (
        - qq(i + 2 * is, j + 2 * js, k + 2 * ks)
        + 8.0 * qq(i + is, j + js, k + ks)
        - 8.0 * qq(i - is, j - js, k - ks)
        + qq(i - 2 * is, j - 2 * js, k - 2 * ks)
      ) * inv12<Real> * dxyzi;
  // clang-format on
};
```

## CMake

### フォーマッター

`pip install cmakelang` で入る `cmake-format` を使う。設定は `.cmake-format.json`。VSCode では拡張機能 `cheshirekow.cmake-format` を入れる。

```shell
# 自動修正
find miso demo -type d -name build -prune -o -type f -name CMakeLists.txt \
  -print0 | xargs -0 cmake-format -c .cmake-format.json -i

# 検証のみ
find miso demo -type d -name build -prune -o -type f -name CMakeLists.txt \
  -print0 | xargs -0 cmake-format -c .cmake-format.json --check
```

## Python

### リンター

```shell
# 自動修正
ruff check pymiso --fix

# 検証のみ
ruff check pymiso
```

### フォーマッター

```shell
# 自動修正
ruff format pymiso

# 検証のみ
ruff format pymiso --check
```

### 静的型解析

```shell
mypy pymiso
```
