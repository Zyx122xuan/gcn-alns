# CyberShake 无共享文件依赖的三条原始样本

从三个规模中按任务类型选取，覆盖两类压缩任务。每段均保留对应 job 的全部原始 uses 行。行号从 1 开始。

## CyberShake_30.xml · ID00004 → ID00000

依赖见第 158 行的 child 和第 160 行的 parent。

父任务在第 26–29 行。

```xml
  <job id="ID00004" namespace="CyberShake" name="PeakValCalcOkaya" version="1.0" runtime="0.63">
    <uses file="Seismogram_FFI_0_1_ID00003.grm" link="input" register="true" transfer="true" optional="false" type="data" size="24000"/>
    <uses file="PeakVals_FFI_0_1_ID00003.bsa" link="output" register="true" transfer="true" optional="false" type="data" size="216"/>
  </job>
```

子任务在第 7–9 行。

```xml
  <job id="ID00000" namespace="CyberShake" name="ZipPSA" version="1.0" runtime="0.07">
    <uses file="Cybershake_PSA.zip" link="output" register="true" transfer="true" optional="false" type="data" size="202"/>
  </job>
```

## CyberShake_50.xml · ID00003 → ID00001

依赖见第 286 行的 child 和第 288 行的 parent。

父任务在第 20–25 行。

```xml
  <job id="ID00003" namespace="CyberShake" name="SeismogramSynthesis" version="1.0" runtime="59.57">
    <uses file="FFI_0_1_txt.variation-s09810-h00000" link="input" register="true" transfer="true" optional="false" type="data" size="2181693"/>
    <uses file="FFI_0_1_subfx.sgt" link="input" register="true" transfer="true" optional="false" type="data" size="273968744"/>
    <uses file="FFI_0_1_subfy.sgt" link="input" register="true" transfer="true" optional="false" type="data" size="273968744"/>
    <uses file="Seismogram_FFI_0_1_ID00003.grm" link="output" register="true" transfer="true" optional="false" type="data" size="24000"/>
  </job>
```

子任务在第 10–12 行。

```xml
  <job id="ID00001" namespace="CyberShake" name="ZipSeis" version="1.0" runtime="0.17">
    <uses file="Cybershake_Seismograms.zip" link="output" register="true" transfer="true" optional="false" type="data" size="37714"/>
  </job>
```

## CyberShake_1000.xml · ID00999 → ID00000

依赖见第 5012 行的 child 和第 5366 行的 parent。

父任务在第 5007–5010 行。

```xml
  <job id="ID00999" namespace="CyberShake" name="PeakValCalcOkaya" version="1.0" runtime="1.17">
    <uses file="Seismogram_FFI_0_4_ID00998.grm" link="input" register="true" transfer="true" optional="false" type="data" size="24000"/>
    <uses file="PeakVals_FFI_0_4_ID00998.bsa" link="output" register="true" transfer="true" optional="false" type="data" size="216"/>
  </job>
```

子任务在第 7–9 行。

```xml
  <job id="ID00000" namespace="CyberShake" name="ZipPSA" version="1.0" runtime="3.81">
    <uses file="Cybershake_PSA.zip" link="output" register="true" transfer="true" optional="false" type="data" size="10608"/>
  </job>
```
