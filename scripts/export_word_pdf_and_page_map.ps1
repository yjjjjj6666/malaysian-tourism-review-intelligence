param(
    [Parameter(Mandatory = $true)]
    [string]$DocumentPath,
    [Parameter(Mandatory = $true)]
    [string]$PdfPath,
    [Parameter(Mandatory = $true)]
    [string]$PageMapPath
)

$ErrorActionPreference = "Stop"
$documentFullPath = (Resolve-Path -LiteralPath $DocumentPath).Path
$pdfFullPath = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $PdfPath))
$pageMapFullPath = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $PageMapPath))
[System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($pdfFullPath)) | Out-Null
[System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($pageMapFullPath)) | Out-Null

$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $document = $word.Documents.Open($documentFullPath, $false, $false)

    foreach ($toc in $document.TablesOfContents) {
        $null = $toc.Update()
    }
    foreach ($tableOfFigures in $document.TablesOfFigures) {
        $null = $tableOfFigures.Update()
    }
    $null = $document.Fields.Update()
    $document.Repaginate()
    $document.Save()

    $lines = New-Object System.Collections.Generic.List[string]
    $captionStyleName = [string]$document.Styles.Item(-35).NameLocal
    $headingOneStyleName = [string]$document.Styles.Item(-2).NameLocal
    for ($paragraphIndex = 1; $paragraphIndex -le $document.Paragraphs.Count; $paragraphIndex++) {
        $paragraph = $document.Paragraphs.Item($paragraphIndex)
        $text = $paragraph.Range.Text.Replace("`r", "").Replace("`a", "").Trim()
        $styleObject = $paragraph.Range.Style
        try {
            $styleName = [string]$styleObject.NameLocal
        }
        catch {
            $styleName = [string]$styleObject
        }
        $isCaptionStyle = $styleName -eq "Caption" -or $styleName -eq $captionStyleName
        $isHeadingOne = $styleName -like "Heading 1*" -or $styleName -eq $headingOneStyleName
        $isCaption = $isCaptionStyle -and ($text.StartsWith("Table ") -or $text.StartsWith("Figure "))
        $isAppendix = $isHeadingOne -and $text.StartsWith("Appendix ")
        if ($isCaption -or $isAppendix) {
            $adjustedPage = $paragraph.Range.Information(1)
            $lines.Add("$text`t$adjustedPage")
        }
    }
    [System.IO.File]::WriteAllLines($pageMapFullPath, $lines, [System.Text.UTF8Encoding]::new($true))
    $document.ExportAsFixedFormat($pdfFullPath, 17)
    Write-Output "Exported PDF: $pdfFullPath"
    Write-Output "Wrote page map: $pageMapFullPath"
    Write-Output "Mapped caption/appendix paragraphs: $($lines.Count)"
}
finally {
    if ($null -ne $document) {
        try { $document.Close(0) } catch {}
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($document)
    }
    if ($null -ne $word) {
        try { $word.Quit() } catch {}
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word)
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
