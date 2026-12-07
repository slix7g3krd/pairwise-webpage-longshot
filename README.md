# pairwise-webpage-longshot

## 领域

应用开发

## 主题

网页长截图导出

## 说明

截取按内容、懒加载按预滚、固定层按一次。

## 目录

- `web/__init__.py`
- `web/longshot.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_longshot.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
