library(AgroR)


trace(dexRbatch::analyze_dbc,edit = T)
trace(AgroR::DIC,edit = T)


data(pomegranate)
#write.table(pomegranate,"./data/pomegranate.csv",sep=",",row.names = F)

?DIC

#(Shapiro-Wilk ("sw"), Lilliefors ("li"), Anderson-Darling ("ad"), Cramer-von Mises ("cvm"), Pearson ("pearson") and Shapiro-Francia ("sf"))
with(pomegranate, DIC(trat, WL)) # tukey

with(pomegranate, DIC(trat, WL, mcomp = "sk", ylab = "Weight loss ('%')"))
with(pomegranate, DIC(trat, WL, mcomp = "duncan", ylab = "Weight loss ('%')"))



