# PM1000 и Coherent — исследование до обучения

См. ../data/Competition_Data/train/PM1000/README.md и ../data/Competition_Data/train/Coherent receiver/dataset_definition.json, особенно output_definition и limitations. [Руководство Novoptel](https://www.novoptel.de/Polarimeter/PM1000_UG.pdf), [Keysight N4391A](https://www.keysight.com/us/en/product/N4391A/optical-modulation-analyzer.html), [пример исследования дорожного движения по SOP](https://opendl.ifip-tc6.org/db/conf/ondm/ondm2023/1570874300.pdf).

## PM1000

Поляриметр на конце линии. S1, S2, S3 описывают баланс горизонтальной и вертикальной, диагональных и круговых поляризаций. Для углов нормируем вектор. DOP — доля поляризованного света, медиана 0,9942. Мощность в мкВт и дБм дублирует одну величину. Деформация меняет двулучепреломление и может поворачивать поляризацию без заметного изменения мощности. Измерение объединяет воздействия вдоль линии, не локализует автомобиль. Медианный интервал 20,31 мс, 5–95% от 13,89 до 32,87 мс. Часы ПК, синхронизация не гарантирована.

Анализ 840 секунд без обучения. Угловой шаг за последнюю секунду AUC 0,463, разброс мощности 0,505. До агрегации в бины по 200 мс удаляем линейный тренд каждой компоненты за (t−1 с, t], считаем комплексные проекции по фактическим временам на целых частотах 1–20 Гц и суммируем квадраты модулей по трём компонентам. Это приближённая спектральная оценка. Полосы 1–2, 3–5, 6–10, 11–15, 16–20 Гц дали AUC 0,465 / 0,540 / 0,423 / 0,493 / 0,551.

Отношение 16–20 к 6–10 Гц дало AUC 0,612, по половинам 0,647 и 0,583. AP 0,071. На блоках 336:504, 504:672, 672:840 AP 0,112 / 0,095 / 0,031 при долях 0,065 / 0,065 / 0,036. 5 из 840 циклических сдвигов включая нулевой дали не меньшую ранговую статистику. Признак выбран после просмотра всех меток, это не независимая оценка. Проверить чувствительность к нерегулярности выборки и алиасингу, границам полос, циклам прибора. Не считать полосы доказанными частотами автомобилей.

## Coherent

Когерентный приёмник восстанавливает квадратуры двух поляризаций, DSP разделяет потоки DP-QPSK. В CSV относительные векторы из столбцов обратного эквалайзера. Оси и идентичность потоков между независимыми захватами не гарантированы. EVM характеризует ошибку символов, spread_deg — угловой разброс. В первой записи 1 млн отсчётов при 80 Гвыб/с дают 12,5 мкс, DSP использует часть. Полагаться на capture_end_upper_unix_us и проверять нижнюю границу начала. Медиана между захватами train/public/private 1,18/1,02/1,58 с. В train 408 из 840 запросов с новым захватом за секунду, 25 положительных против 17 из остальных 432. Не использовать график захватов как предиктор. Не дублировать один захват как независимые наблюдения.

Для последнего доступного захвата средний шаг двух потоков дал AUC 0,585, AP 0,076. Ранее AUC 0,611 относился к среднему пяти удержанных значений. Ни на одном соседнем переходе перестановка не уменьшила средний угол. Шаг оси normalize(p0−p1) дал AUC 0,488, AP 0,089. Изменение середины (p0+p1)/2 дало AUC 0,588, AP 0,067. Абсолютное изменение угла между потоками дало AUC 0,577. Возможны эффекты качества DSP. При общем жёстком вращении угол сохраняется.

Для Fusion проверять приращение к одному и тому же временному контролю. Сопоставлять PM с интервалами захватов, учитывать надёжность и пропуски. Сравнить с задержанными и сдвинутыми признаками, проверять AP по блокам и группам проездов. Не включать DAS в оптику. Ни один результат пока не доказывает улучшение Public.

## Воспроизведение

Python из .venv, рабочий каталог — корень проекта. Только чтение. В выводе test идут число наблюдений, AP и три AUC (весь train, первая и вторая половины). Последние строки 0–4 соответствуют пяти полосам.

````python
from fibre_vehicle_detection.data.optical_reader import *
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score as auc,average_precision_score as ap
cfg=OmegaConf.load('configs/preprocess/fusion.yaml')
for name in ['train','public_test','private_test']:
 p=Path('../data/Competition_Data')/name
 t=np.loadtxt(p/'query_index.csv',delimiter=',',skiprows=1,usecols=3,dtype=np.int64)
 pm=read_pm1000(p/'PM1000',cfg)
 c=read_coherent(p/'Coherent receiver/stokes.csv')
 a,b=[unit_vectors(np.stack([c[k] for k in ks],1)) for ks in COHERENT_POLARISATIONS]
 def step(a,b):return angle_deg(a[1:],b[:-1])
 direct=(step(a,a)+step(b,b))/2
 swap=(step(a,b)+step(b,a))/2
 sep=180-angle_deg(a,b)
 u=c[COHERENT_TIME]
 v=pm[PM1000_TIME]
 def stats(x):return np.round(np.percentile(x,[5,50,95]),4)
 print(name,len(u),len(v),'dt',stats(np.diff(u)/1e6),stats(np.diff(v)/1000),'dop',stats(pm['DOP']))
 print('angle',stats(direct),stats(sep),'swaps',sum(swap<direct),'fresh',np.mean(np.diff(u.searchsorted(t,'right'))>0))
 if name!='train':continue
 y=np.loadtxt(p/'train_query_labels.csv',delimiter=',',skiprows=1,usecols=4)
 def test(k,x):
  mask=np.isfinite(x)
  print(k,mask.sum(),round(ap(y[mask],x[mask]),3),[round(auc(y[i],x[i]),3) for i in [mask,mask&(np.arange(len(t))<420),mask&(np.arange(len(t))>=420)]])
 ix=u.searchsorted(t,'right')-1
 for k,x in [('direct',direct),('matched',np.minimum(direct,swap)),('gap',np.diff(u)),('sep',sep[1:]),('dsep',abs(np.diff(sep))),('evmdiff',abs(c['p0_evm']-c['p1_evm'])[1:]),('spreadmax',np.maximum(c['p0_spread_deg'],c['p1_spread_deg'])[1:])]:
  test(k,x[ix-1])
 print('age',stats((t-u[ix])/1e6))
 s=unit_vectors(np.stack([pm[k] for k in PM1000_STOKES],1))
 axis=unit_vectors(a-b)
 mid=(a+b)/2
 common=step(axis,axis)[ix-1]
 diff=np.rad2deg(np.linalg.norm(np.diff(mid,axis=0),axis=1))[ix-1]
 fresh=t-u[ix]<1e6
 for k,x in [('direct',direct[ix-1]),('axis',common),('mid',diff),('dsep',abs(np.diff(sep))[ix-1])]:
  test(k,x)
  print('fresh/stale',[(m.sum(),y[m].sum(),round(auc(y[m],x[m]),3),round(ap(y[m],x[m]),3)) for m in (fresh,~fresh)])

 f=[]
 for q in t:
  i,j=v.searchsorted([q-1000000,q],side='right')
  r=s[i:j]
  if j-i<20 or np.max(np.diff(v[i:j]))>80000:
   f.append([np.nan]*8);continue
  h=step(r,r)
  f.append([np.mean(h),np.percentile(h,95),np.linalg.norm(r.std(0)),np.linalg.norm(np.diff(r,n=2,axis=0),axis=1).mean(),pm['DOP'][i:j].std(),pm[PM1000_POWER_DBM][i:j].std(),np.linalg.norm(r[-1]-r[0]),np.linalg.norm(r[-1]-r[0])/h.sum()])
 for k,x in zip(['mean','p95','disp','2diff','dopstd','powerstd','net','straight'],np.array(f).T):test(k,x)
 f=[]
 for q in t:
  i,j=v.searchsorted([q-1000000,q],side='right')
  r=s[i:j]
  time=(v[i:j]-q)/1e6
  trend=np.stack([np.ones(len(time)),time],1)
  r=r-trend@np.linalg.lstsq(trend,r,rcond=None)[0]
  spec=np.sum(abs(np.exp(-2j*np.pi*np.arange(1,21)[:,None]*time)@r)**2,axis=1)/len(time)**2
  f.append([spec[:2].sum(),spec[2:5].sum(),spec[5:10].sum(),spec[10:15].sum(),spec[15:].sum()])
 from scipy.stats import rankdata
 l,m,h,j,k=np.array(f).T
 for key,x in [('negative6',-h),('ratio',k/h),('ratio2',(m+k)/h),('count',np.diff(v.searchsorted(np.r_[t[0]-1000000,t])))]:
  test(key,x)
  r=rankdata(x)
  print('shift',np.mean([np.roll(y,i)@r>=y@r for i in range(len(y))]),'folds',[round(ap(y[i:i+168],x[i:i+168]),3) for i in (336,504,672)])
 for key,x in enumerate(np.array(f).T):test(key,x)```
````
