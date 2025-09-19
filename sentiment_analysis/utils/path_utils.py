"""
路径工具模块
提供路径操作、文件处理等工具函数
"""

import os
import shutil
from pathlib import Path
from typing import Union, List, Optional, Dict, Any
import json
import yaml
import pickle
from config import config


def ensure_dir(dir_path: Union[str, Path]) -> Path:
    """
    确保目录存在，如果不存在则创建
    
    Args:
        dir_path: 目录路径
        
    Returns:
        Path对象
    """
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def ensure_file_dir(file_path: Union[str, Path]) -> Path:
    """
    确保文件所在目录存在
    
    Args:
        file_path: 文件路径
        
    Returns:
        文件路径的Path对象
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path


def get_project_root() -> Path:
    """获取项目根目录"""
    return config.PROJECT_ROOT


def get_relative_path(path: Union[str, Path], relative_to: Union[str, Path] = None) -> Path:
    """
    获取相对路径
    
    Args:
        path: 目标路径
        relative_to: 相对于的路径，默认为项目根目录
        
    Returns:
        相对路径
    """
    if relative_to is None:
        relative_to = get_project_root()
    
    path = Path(path)
    relative_to = Path(relative_to)
    
    try:
        return path.relative_to(relative_to)
    except ValueError:
        # 如果无法计算相对路径，返回绝对路径
        return path.absolute()


def get_absolute_path(path: Union[str, Path], relative_to: Union[str, Path] = None) -> Path:
    """
    获取绝对路径
    
    Args:
        path: 路径
        relative_to: 如果path是相对路径，相对于的基础路径
        
    Returns:
        绝对路径
    """
    path = Path(path)
    
    if path.is_absolute():
        return path
    
    if relative_to is None:
        relative_to = get_project_root()
    
    return Path(relative_to) / path


def list_files(
    directory: Union[str, Path],
    pattern: str = "*",
    recursive: bool = False,
    include_dirs: bool = False
) -> List[Path]:
    """
    列出目录中的文件
    
    Args:
        directory: 目录路径
        pattern: 文件名模式
        recursive: 是否递归搜索
        include_dirs: 是否包含目录
        
    Returns:
        文件路径列表
    """
    directory = Path(directory)
    
    if not directory.exists():
        return []
    
    if recursive:
        files = directory.rglob(pattern)
    else:
        files = directory.glob(pattern)
    
    result = []
    for file_path in files:
        if file_path.is_file() or (include_dirs and file_path.is_dir()):
            result.append(file_path)
    
    return sorted(result)


def copy_file(src: Union[str, Path], dst: Union[str, Path], create_dirs: bool = True) -> bool:
    """
    复制文件
    
    Args:
        src: 源文件路径
        dst: 目标文件路径
        create_dirs: 是否创建目标目录
        
    Returns:
        是否成功
    """
    try:
        src = Path(src)
        dst = Path(dst)
        
        if not src.exists():
            return False
        
        if create_dirs:
            ensure_file_dir(dst)
        
        shutil.copy2(src, dst)
        return True
    except Exception:
        return False


def move_file(src: Union[str, Path], dst: Union[str, Path], create_dirs: bool = True) -> bool:
    """
    移动文件
    
    Args:
        src: 源文件路径
        dst: 目标文件路径
        create_dirs: 是否创建目标目录
        
    Returns:
        是否成功
    """
    try:
        src = Path(src)
        dst = Path(dst)
        
        if not src.exists():
            return False
        
        if create_dirs:
            ensure_file_dir(dst)
        
        shutil.move(str(src), str(dst))
        return True
    except Exception:
        return False


def delete_file(file_path: Union[str, Path]) -> bool:
    """
    删除文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        是否成功
    """
    try:
        file_path = Path(file_path)
        if file_path.exists():
            file_path.unlink()
        return True
    except Exception:
        return False


def delete_directory(dir_path: Union[str, Path], force: bool = False) -> bool:
    """
    删除目录
    
    Args:
        dir_path: 目录路径
        force: 是否强制删除（包含文件的目录）
        
    Returns:
        是否成功
    """
    try:
        dir_path = Path(dir_path)
        
        if not dir_path.exists():
            return True
        
        if force:
            shutil.rmtree(dir_path)
        else:
            dir_path.rmdir()  # 仅删除空目录
        
        return True
    except Exception:
        return False


def get_file_size(file_path: Union[str, Path]) -> int:
    """
    获取文件大小（字节）
    
    Args:
        file_path: 文件路径
        
    Returns:
        文件大小
    """
    file_path = Path(file_path)
    if file_path.exists() and file_path.is_file():
        return file_path.stat().st_size
    return 0


def get_directory_size(dir_path: Union[str, Path]) -> int:
    """
    获取目录大小（字节）
    
    Args:
        dir_path: 目录路径
        
    Returns:
        目录大小
    """
    dir_path = Path(dir_path)
    if not dir_path.exists():
        return 0
    
    total_size = 0
    for file_path in dir_path.rglob('*'):
        if file_path.is_file():
            total_size += file_path.stat().st_size
    
    return total_size


def format_file_size(size_bytes: int) -> str:
    """
    格式化文件大小
    
    Args:
        size_bytes: 字节数
        
    Returns:
        格式化后的大小字符串
    """
    if size_bytes == 0:
        return "0 B"
    
    units = ['B', 'KB', 'MB', 'GB', 'TB']
    unit_index = 0
    size = float(size_bytes)
    
    while size >= 1024 and unit_index < len(units) - 1:
        size /= 1024
        unit_index += 1
    
    return f"{size:.2f} {units[unit_index]}"


def save_json(data: Any, file_path: Union[str, Path], indent: int = 2, ensure_ascii: bool = False) -> bool:
    """
    保存JSON文件
    
    Args:
        data: 要保存的数据
        file_path: 文件路径
        indent: 缩进
        ensure_ascii: 是否确保ASCII编码
        
    Returns:
        是否成功
    """
    try:
        file_path = ensure_file_dir(file_path)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii)
        
        return True
    except Exception:
        return False


def load_json(file_path: Union[str, Path]) -> Optional[Any]:
    """
    加载JSON文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        加载的数据，失败返回None
    """
    try:
        file_path = Path(file_path)
        
        if not file_path.exists():
            return None
        
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def save_yaml(data: Any, file_path: Union[str, Path], default_flow_style: bool = False) -> bool:
    """
    保存YAML文件
    
    Args:
        data: 要保存的数据
        file_path: 文件路径
        default_flow_style: 默认流样式
        
    Returns:
        是否成功
    """
    try:
        file_path = ensure_file_dir(file_path)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=default_flow_style, allow_unicode=True)
        
        return True
    except Exception:
        return False


def load_yaml(file_path: Union[str, Path]) -> Optional[Any]:
    """
    加载YAML文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        加载的数据，失败返回None
    """
    try:
        file_path = Path(file_path)
        
        if not file_path.exists():
            return None
        
        with open(file_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except Exception:
        return None


def save_pickle(data: Any, file_path: Union[str, Path]) -> bool:
    """
    保存Pickle文件
    
    Args:
        data: 要保存的数据
        file_path: 文件路径
        
    Returns:
        是否成功
    """
    try:
        file_path = ensure_file_dir(file_path)
        
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        
        return True
    except Exception:
        return False


def load_pickle(file_path: Union[str, Path]) -> Optional[Any]:
    """
    加载Pickle文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        加载的数据，失败返回None
    """
    try:
        file_path = Path(file_path)
        
        if not file_path.exists():
            return None
        
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def clean_filename(filename: str) -> str:
    """
    清理文件名，移除非法字符
    
    Args:
        filename: 原始文件名
        
    Returns:
        清理后的文件名
    """
    # Windows和Linux都不允许的字符
    illegal_chars = ['<', '>', ':', '"', '|', '?', '*', '/', '\\']
    
    clean_name = filename
    for char in illegal_chars:
        clean_name = clean_name.replace(char, '_')
    
    # 移除前后空格和点
    clean_name = clean_name.strip(' .')
    
    # 确保不为空
    if not clean_name:
        clean_name = "unnamed"
    
    return clean_name


def get_unique_filename(file_path: Union[str, Path]) -> Path:
    """
    获取唯一文件名（如果文件已存在，添加数字后缀）
    
    Args:
        file_path: 文件路径
        
    Returns:
        唯一的文件路径
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        return file_path
    
    base_name = file_path.stem
    suffix = file_path.suffix
    parent = file_path.parent
    
    counter = 1
    while True:
        new_name = f"{base_name}_{counter}{suffix}"
        new_path = parent / new_name
        
        if not new_path.exists():
            return new_path
        
        counter += 1


def is_empty_directory(dir_path: Union[str, Path]) -> bool:
    """
    检查目录是否为空
    
    Args:
        dir_path: 目录路径
        
    Returns:
        是否为空目录
    """
    dir_path = Path(dir_path)
    
    if not dir_path.exists() or not dir_path.is_dir():
        return False
    
    try:
        next(dir_path.iterdir())
        return False
    except StopIteration:
        return True


def test_path_utils():
    """测试路径工具函数"""
    # 测试目录创建
    test_dir = config.PROJECT_ROOT / "test_temp"
    ensure_dir(test_dir)
    print(f"创建测试目录: {test_dir}")
    
    # 测试文件操作
    test_file = test_dir / "test.txt"
    with open(test_file, 'w', encoding='utf-8') as f:
        f.write("测试内容")
    
    print(f"文件大小: {format_file_size(get_file_size(test_file))}")
    
    # 测试JSON操作
    test_data = {"name": "测试", "value": 123}
    json_file = test_dir / "test.json"
    save_json(test_data, json_file)
    loaded_data = load_json(json_file)
    print(f"JSON测试: {loaded_data}")
    
    # 清理测试文件
    delete_directory(test_dir, force=True)
    print("清理测试文件完成")


if __name__ == "__main__":
    test_path_utils()