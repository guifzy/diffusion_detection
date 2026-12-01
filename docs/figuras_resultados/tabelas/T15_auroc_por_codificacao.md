**AUROC dos braços por faixa de codificação (pós-hoc)**

| Base | Modelo | Braço | Estratificador | Faixa | Reais | Falsos | AUROC [IC 95%] |
|---|---|---|---|---|---|---|---|
| Treino (OOF) | Ridge (primário) | Espacial | bpp | bpp<0.07 | 29 | 1181 | 0,928 [0,851; 0,976] |
| Treino (OOF) | Ridge (primário) | Espacial | bpp | bpp 0.07-0.15 | 92 | 99 | 0,926 [0,882; 0,962] |
| Treino (OOF) | Ridge (primário) | Espacial | bpp | bpp>=0.15 | 93 | 4 | NA |
| Treino (OOF) | Ridge (primário) | Espacial | fps | fps=16 | 0 | 429 | NA |
| Treino (OOF) | Ridge (primário) | Espacial | fps | fps=24 | 43 | 855 | 0,889 [0,832; 0,941] |
| Treino (OOF) | Ridge (primário) | Espacial | fps | fps>=25 | 171 | 0 | NA |
| Reservados abertos | Ridge (primário) | Espacial | bpp | bpp<0.07 | 33 | 320 | 0,894 [0,818; 0,960] |
| Reservados abertos | Ridge (primário) | Espacial | bpp | bpp 0.07-0.15 | 69 | 21 | 0,844 [0,663; 0,954] |
| Reservados abertos | Ridge (primário) | Espacial | bpp | bpp>=0.15 | 69 | 1 | NA |
| Reservados abertos | Ridge (primário) | Espacial | fps | fps=16 | 0 | 114 | NA |
| Reservados abertos | Ridge (primário) | Espacial | fps | fps=24 | 60 | 228 | 0,823 [0,733; 0,894] |
| Reservados abertos | Ridge (primário) | Espacial | fps | fps>=25 | 111 | 0 | NA |
| Reservados comerciais | Ridge (primário) | Espacial | bpp | bpp<0.07 | 44 | 0 | NA |
| Reservados comerciais | Ridge (primário) | Espacial | bpp | bpp 0.07-0.15 | 92 | 94 | 0,753 [0,650; 0,851] |
| Reservados comerciais | Ridge (primário) | Espacial | bpp | bpp>=0.15 | 92 | 76 | 0,584 [0,489; 0,680] |
| Reservados comerciais | Ridge (primário) | Espacial | fps | fps=16 | 0 | 0 | NA |
| Reservados comerciais | Ridge (primário) | Espacial | fps | fps=24 | 80 | 128 | 0,632 [0,518; 0,735] |
| Reservados comerciais | Ridge (primário) | Espacial | fps | fps>=25 | 148 | 42 | 0,838 [0,765; 0,911] |
| Treino (OOF) | Ridge (primário) | Espacial + temporal | bpp | bpp<0.07 | 29 | 1181 | 0,955 [0,922; 0,980] |
| Treino (OOF) | Ridge (primário) | Espacial + temporal | bpp | bpp 0.07-0.15 | 92 | 99 | 0,939 [0,899; 0,972] |
| Treino (OOF) | Ridge (primário) | Espacial + temporal | bpp | bpp>=0.15 | 93 | 4 | NA |
| Treino (OOF) | Ridge (primário) | Espacial + temporal | fps | fps=16 | 0 | 429 | NA |
| Treino (OOF) | Ridge (primário) | Espacial + temporal | fps | fps=24 | 43 | 855 | 0,894 [0,841; 0,937] |
| Treino (OOF) | Ridge (primário) | Espacial + temporal | fps | fps>=25 | 171 | 0 | NA |
| Reservados abertos | Ridge (primário) | Espacial + temporal | bpp | bpp<0.07 | 33 | 320 | 0,878 [0,696; 0,976] |
| Reservados abertos | Ridge (primário) | Espacial + temporal | bpp | bpp 0.07-0.15 | 69 | 21 | 0,842 [0,672; 0,945] |
| Reservados abertos | Ridge (primário) | Espacial + temporal | bpp | bpp>=0.15 | 69 | 1 | NA |
| Reservados abertos | Ridge (primário) | Espacial + temporal | fps | fps=16 | 0 | 114 | NA |
| Reservados abertos | Ridge (primário) | Espacial + temporal | fps | fps=24 | 60 | 228 | 0,741 [0,618; 0,855] |
| Reservados abertos | Ridge (primário) | Espacial + temporal | fps | fps>=25 | 111 | 0 | NA |
| Reservados comerciais | Ridge (primário) | Espacial + temporal | bpp | bpp<0.07 | 44 | 0 | NA |
| Reservados comerciais | Ridge (primário) | Espacial + temporal | bpp | bpp 0.07-0.15 | 92 | 94 | 0,838 [0,732; 0,925] |
| Reservados comerciais | Ridge (primário) | Espacial + temporal | bpp | bpp>=0.15 | 92 | 76 | 0,650 [0,539; 0,751] |
| Reservados comerciais | Ridge (primário) | Espacial + temporal | fps | fps=16 | 0 | 0 | NA |
| Reservados comerciais | Ridge (primário) | Espacial + temporal | fps | fps=24 | 80 | 128 | 0,605 [0,450; 0,751] |
| Reservados comerciais | Ridge (primário) | Espacial + temporal | fps | fps>=25 | 148 | 42 | 0,831 [0,721; 0,918] |
| Treino (OOF) | Random Forest | Espacial | bpp | bpp<0.07 | 29 | 1181 | 0,942 [0,882; 0,988] |
| Treino (OOF) | Random Forest | Espacial | bpp | bpp 0.07-0.15 | 92 | 99 | 0,938 [0,904; 0,967] |
| Treino (OOF) | Random Forest | Espacial | bpp | bpp>=0.15 | 93 | 4 | NA |
| Treino (OOF) | Random Forest | Espacial | fps | fps=16 | 0 | 429 | NA |
| Treino (OOF) | Random Forest | Espacial | fps | fps=24 | 43 | 855 | 0,854 [0,807; 0,898] |
| Treino (OOF) | Random Forest | Espacial | fps | fps>=25 | 171 | 0 | NA |
| Reservados abertos | Random Forest | Espacial | bpp | bpp<0.07 | 33 | 320 | 0,950 [0,906; 0,986] |
| Reservados abertos | Random Forest | Espacial | bpp | bpp 0.07-0.15 | 69 | 21 | 0,939 [0,846; 0,993] |
| Reservados abertos | Random Forest | Espacial | bpp | bpp>=0.15 | 69 | 1 | NA |
| Reservados abertos | Random Forest | Espacial | fps | fps=16 | 0 | 114 | NA |
| Reservados abertos | Random Forest | Espacial | fps | fps=24 | 60 | 228 | 0,796 [0,710; 0,867] |
| Reservados abertos | Random Forest | Espacial | fps | fps>=25 | 111 | 0 | NA |
| Reservados comerciais | Random Forest | Espacial | bpp | bpp<0.07 | 44 | 0 | NA |
| Reservados comerciais | Random Forest | Espacial | bpp | bpp 0.07-0.15 | 92 | 94 | 0,759 [0,636; 0,866] |
| Reservados comerciais | Random Forest | Espacial | bpp | bpp>=0.15 | 92 | 76 | 0,566 [0,446; 0,674] |
| Reservados comerciais | Random Forest | Espacial | fps | fps=16 | 0 | 0 | NA |
| Reservados comerciais | Random Forest | Espacial | fps | fps=24 | 80 | 128 | 0,539 [0,408; 0,662] |
| Reservados comerciais | Random Forest | Espacial | fps | fps>=25 | 148 | 42 | 0,921 [0,848; 0,979] |
| Treino (OOF) | Random Forest | Espacial + temporal | bpp | bpp<0.07 | 29 | 1181 | 0,997 [0,994; 1,000] |
| Treino (OOF) | Random Forest | Espacial + temporal | bpp | bpp 0.07-0.15 | 92 | 99 | 0,984 [0,968; 0,995] |
| Treino (OOF) | Random Forest | Espacial + temporal | bpp | bpp>=0.15 | 93 | 4 | NA |
| Treino (OOF) | Random Forest | Espacial + temporal | fps | fps=16 | 0 | 429 | NA |
| Treino (OOF) | Random Forest | Espacial + temporal | fps | fps=24 | 43 | 855 | 0,935 [0,893; 0,971] |
| Treino (OOF) | Random Forest | Espacial + temporal | fps | fps>=25 | 171 | 0 | NA |
| Reservados abertos | Random Forest | Espacial + temporal | bpp | bpp<0.07 | 33 | 320 | 0,928 [0,814; 0,989] |
| Reservados abertos | Random Forest | Espacial + temporal | bpp | bpp 0.07-0.15 | 69 | 21 | 0,890 [0,816; 0,970] |
| Reservados abertos | Random Forest | Espacial + temporal | bpp | bpp>=0.15 | 69 | 1 | NA |
| Reservados abertos | Random Forest | Espacial + temporal | fps | fps=16 | 0 | 114 | NA |
| Reservados abertos | Random Forest | Espacial + temporal | fps | fps=24 | 60 | 228 | 0,875 [0,798; 0,940] |
| Reservados abertos | Random Forest | Espacial + temporal | fps | fps>=25 | 111 | 0 | NA |
| Reservados comerciais | Random Forest | Espacial + temporal | bpp | bpp<0.07 | 44 | 0 | NA |
| Reservados comerciais | Random Forest | Espacial + temporal | bpp | bpp 0.07-0.15 | 92 | 94 | 0,858 [0,802; 0,913] |
| Reservados comerciais | Random Forest | Espacial + temporal | bpp | bpp>=0.15 | 92 | 76 | 0,795 [0,695; 0,879] |
| Reservados comerciais | Random Forest | Espacial + temporal | fps | fps=16 | 0 | 0 | NA |
| Reservados comerciais | Random Forest | Espacial + temporal | fps | fps=24 | 80 | 128 | 0,836 [0,711; 0,939] |
| Reservados comerciais | Random Forest | Espacial + temporal | fps | fps>=25 | 148 | 42 | 0,791 [0,696; 0,876] |
| Treino (OOF) | Boosting | Espacial | bpp | bpp<0.07 | 29 | 1181 | 0,907 [0,842; 0,960] |
| Treino (OOF) | Boosting | Espacial | bpp | bpp 0.07-0.15 | 92 | 99 | 0,926 [0,889; 0,956] |
| Treino (OOF) | Boosting | Espacial | bpp | bpp>=0.15 | 93 | 4 | NA |
| Treino (OOF) | Boosting | Espacial | fps | fps=16 | 0 | 429 | NA |
| Treino (OOF) | Boosting | Espacial | fps | fps=24 | 43 | 855 | 0,878 [0,828; 0,921] |
| Treino (OOF) | Boosting | Espacial | fps | fps>=25 | 171 | 0 | NA |
| Reservados abertos | Boosting | Espacial | bpp | bpp<0.07 | 33 | 320 | 0,882 [0,788; 0,957] |
| Reservados abertos | Boosting | Espacial | bpp | bpp 0.07-0.15 | 69 | 21 | 0,898 [0,797; 0,972] |
| Reservados abertos | Boosting | Espacial | bpp | bpp>=0.15 | 69 | 1 | NA |
| Reservados abertos | Boosting | Espacial | fps | fps=16 | 0 | 114 | NA |
| Reservados abertos | Boosting | Espacial | fps | fps=24 | 60 | 228 | 0,827 [0,755; 0,892] |
| Reservados abertos | Boosting | Espacial | fps | fps>=25 | 111 | 0 | NA |
| Reservados comerciais | Boosting | Espacial | bpp | bpp<0.07 | 44 | 0 | NA |
| Reservados comerciais | Boosting | Espacial | bpp | bpp 0.07-0.15 | 92 | 94 | 0,714 [0,601; 0,831] |
| Reservados comerciais | Boosting | Espacial | bpp | bpp>=0.15 | 92 | 76 | 0,580 [0,462; 0,676] |
| Reservados comerciais | Boosting | Espacial | fps | fps=16 | 0 | 0 | NA |
| Reservados comerciais | Boosting | Espacial | fps | fps=24 | 80 | 128 | 0,506 [0,374; 0,630] |
| Reservados comerciais | Boosting | Espacial | fps | fps>=25 | 148 | 42 | 0,898 [0,820; 0,964] |
| Treino (OOF) | Boosting | Espacial + temporal | bpp | bpp<0.07 | 29 | 1181 | 0,999 [0,998; 1,000] |
| Treino (OOF) | Boosting | Espacial + temporal | bpp | bpp 0.07-0.15 | 92 | 99 | 0,991 [0,980; 0,998] |
| Treino (OOF) | Boosting | Espacial + temporal | bpp | bpp>=0.15 | 93 | 4 | NA |
| Treino (OOF) | Boosting | Espacial + temporal | fps | fps=16 | 0 | 429 | NA |
| Treino (OOF) | Boosting | Espacial + temporal | fps | fps=24 | 43 | 855 | 0,974 [0,950; 0,992] |
| Treino (OOF) | Boosting | Espacial + temporal | fps | fps>=25 | 171 | 0 | NA |
| Reservados abertos | Boosting | Espacial + temporal | bpp | bpp<0.07 | 33 | 320 | 0,953 [0,847; 1,000] |
| Reservados abertos | Boosting | Espacial + temporal | bpp | bpp 0.07-0.15 | 69 | 21 | 0,974 [0,941; 0,998] |
| Reservados abertos | Boosting | Espacial + temporal | bpp | bpp>=0.15 | 69 | 1 | NA |
| Reservados abertos | Boosting | Espacial + temporal | fps | fps=16 | 0 | 114 | NA |
| Reservados abertos | Boosting | Espacial + temporal | fps | fps=24 | 60 | 228 | 0,921 [0,820; 0,992] |
| Reservados abertos | Boosting | Espacial + temporal | fps | fps>=25 | 111 | 0 | NA |
| Reservados comerciais | Boosting | Espacial + temporal | bpp | bpp<0.07 | 44 | 0 | NA |
| Reservados comerciais | Boosting | Espacial + temporal | bpp | bpp 0.07-0.15 | 92 | 94 | 0,903 [0,856; 0,947] |
| Reservados comerciais | Boosting | Espacial + temporal | bpp | bpp>=0.15 | 92 | 76 | 0,856 [0,757; 0,934] |
| Reservados comerciais | Boosting | Espacial + temporal | fps | fps=16 | 0 | 0 | NA |
| Reservados comerciais | Boosting | Espacial + temporal | fps | fps=24 | 80 | 128 | 0,883 [0,734; 0,989] |
| Reservados comerciais | Boosting | Espacial + temporal | fps | fps>=25 | 148 | 42 | 0,721 [0,608; 0,826] |
