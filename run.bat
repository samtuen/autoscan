@echo off
REM 纸币编号识别系统启动脚本

echo ========================================
echo 纸币编号识别系统
echo ========================================
echo.

echo 使用说明:
echo   (无参数)        - 批量识别分类（快速模式）
echo   diagnostic      - 诊断模式
echo   precision       - 高精度模式（速度慢但准确率高）
echo   clean           - 清理可疑分类
echo   fix             - 合并错误分类
echo.

REM 检查参数
if "%1"=="" (
    echo 正在执行批量识别分类（快速模式）...
    echo.
    python bill_classifier.py
) else if "%1"=="diagnostic" (
    echo 正在执行诊断模式...
    echo.
    python bill_classifier_diagnostic.py
) else if "%1"=="precision" (
    echo 正在执行高精度模式...
    echo.
    python bill_classifier_precision.py
) else if "%1"=="clean" (
    echo 正在清理可疑分类...
    echo.
    python clean_suspicious.py
) else if "%1"=="fix" (
    echo 正在合并错误分类...
    echo.
    python fix_merge.py
) else (
    echo [错误] 未知命令: %1
    echo.
    pause
    exit /b 2
)

set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo ========================================
if "%EXIT_CODE%"=="0" (
    echo 执行完成!
) else (
    echo [错误] 执行失败，退出码: %EXIT_CODE%
)
echo ========================================
pause
exit /b %EXIT_CODE%
