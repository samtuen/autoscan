# 纸币编号识别系统启动脚本 (PowerShell)

Write-Host "========================================"  -ForegroundColor Cyan
Write-Host "纸币编号识别系统" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "使用说明:" -ForegroundColor Yellow
Write-Host "  (无参数)        - 批量识别分类（快速模式）"
Write-Host "  diagnostic      - 诊断模式"
Write-Host "  precision       - 高精度模式（速度慢但准确率高）"
Write-Host "  clean           - 清理可疑分类"
Write-Host "  fix             - 合并错误分类"
Write-Host ""

# 检查参数
if ($args.Count -eq 0) {
    Write-Host "正在执行批量识别分类（快速模式）..." -ForegroundColor Cyan
    Write-Host ""
    python bill_classifier.py
} elseif ($args[0] -eq "diagnostic") {
    Write-Host "正在执行诊断模式..." -ForegroundColor Cyan
    Write-Host ""
    python bill_classifier_diagnostic.py
} elseif ($args[0] -eq "precision") {
    Write-Host "正在执行高精度模式..." -ForegroundColor Cyan
    Write-Host ""
    python bill_classifier_precision.py
} elseif ($args[0] -eq "clean") {
    Write-Host "正在清理可疑分类..." -ForegroundColor Cyan
    Write-Host ""
    python clean_suspicious.py
} elseif ($args[0] -eq "fix") {
    Write-Host "正在合并错误分类..." -ForegroundColor Cyan
    Write-Host ""
    python fix_merge.py
} else {
    Write-Host "[错误] 未知命令: $($args[0])" -ForegroundColor Red
    exit 2
}

$exitCode = $LASTEXITCODE

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
if ($exitCode -eq 0) {
    Write-Host "执行完成!" -ForegroundColor Cyan
} else {
    Write-Host "[错误] 执行失败，退出码: $exitCode" -ForegroundColor Red
}
Write-Host "========================================" -ForegroundColor Cyan
exit $exitCode
