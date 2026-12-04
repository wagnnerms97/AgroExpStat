library(AgroR)


#data(pomegranate)
#write.table(pomegranate,"./data/pomegranate.csv",sep=",",row.names = F)




#data(enxofre)
#write.table(enxofre,"./data/enxofre.csv",sep=",",row.names = F)



trace(dexRbatch::analyze_dbc,edit = T)
trace(AgroR::FAT2DIC,edit = T)

#The table of analysis of variance, the test of normality of errors (Shapiro-Wilk ("sw"), Lilliefors ("li"), Anderson-Darling ("ad"), Cramer-von Mises ("cvm"), Pearson ("pearson") and Shapiro-Francia ("sf")), the test of homogeneity of variances (Bartlett ("bt") or Levene ("levene")), the test of independence of Durbin-Watson errors, the test of multiple comparisons (Tukey ("tukey"), LSD ("lsd"), Scott-Knott ("sk") or Duncan ("duncan"))
#


opc_norm = c("sw","li","ad","pearson","cvm","sf")
opc_homog = c("bt","levene")
opc_teste = c("tukey","sk","lsd","duncan")


# 1 - DIC -----------------------------------------------------------------
# 1.1 - DBC 1 FATOR -------------------------------------------------------
data(pomegranate)
write.csv(pomegranate, "./data/pomegranate.csv", row.names = FALSE)
shell("cls");with(pomegranate, DIC(trat,  WL))


# 1.2 - DBC 1 FATOR -------------------------------------------------------
data(cloro)
write.csv(cloro, "./data/cloro.csv", row.names = FALSE)
shell("cls");with(cloro, FAT2DIC(f1, f2, resp))

# 2 - DBC -----------------------------------------------------------------
# 2.1 - DBC 1 FATOR -------------------------------------------------------

data(laranja)
write.table(laranja,"./data/laranja.csv",sep=",",row.names = F)
shell("cls");with(
  laranja,DBC(
    trat,
    bloco,
    resp,
    norm = opc_norm[1],
    homog = opc_homog[1],
    mcomp = opc_teste[1]
  )
)

# 2.2 - DBC 2 FATORES -------------------------------------------------------

#Sem interacao
data(covercrops)
write.table(covercrops,"./data/covercrops.csv",sep=",",row.names = F)
shell("cls");with(covercrops,FAT2DBC(
  A, B, Bloco, Resp,
  norm = opc_norm[1],
  homog = opc_homog[2],
  mcomp = opc_teste[1]
))

#Com interacao
data(cloro)
write.table(cloro,"./data/cloro.csv",sep=",",row.names = F)
shell("cls");with(cloro,FAT2DBC(
  f1, f2, bloco, resp,
  norm = opc_norm[2],
  homog = opc_homog[2],
  mcomp = opc_teste[1]
  
))
