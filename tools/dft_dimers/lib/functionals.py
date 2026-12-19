"""The 100 exchange-correlation functionals (plus 20 empirical-dispersion variants) of the DFT bond formation/breaking campaign, from the first local
density approximations to recent meta-GGAs and range-separated hybrids, in the order of Perdew's ladder and,
within each rung, of publication. Every entry: (id, --xc of catrina-scf (libxc names), rung, year, reference).
Notes: '-D' functionals (B97-D) run without their empirical dispersion term (CATRINA has none); VV10 nonlocal
correlation (B97M-V, wB97X-V, wB97M-V) is evaluated where the Hamiltonian supports it (see the support table
written by the probe). Double hybrids are not included: CATRINA's Kohn-Sham programs have no MP2 term for them.
Python >= 3.6, standard library only."""

FUNCTIONALS = [
    # ---------------------------------------------------------------- rung 1: LDA
    ("Slater", "LDA_X", "LDA", 1951, "Dirac 1930; Slater, Phys. Rev. 81, 385 (1951) (exchange only)"),
    ("SWigner", "LDA_X,LDA_C_WIGNER", "LDA", 1934, "Wigner, Phys. Rev. 46, 1002 (1934)"),
    ("SHL", "LDA_X,LDA_C_HL", "LDA", 1971, "Hedin & Lundqvist, J. Phys. C 4, 2064 (1971)"),
    ("SVWN3", "LDA_X,LDA_C_VWN_3", "LDA", 1980, "Vosko, Wilk & Nusair, Can. J. Phys. 58, 1200 (1980)"),
    ("SVWN5", "LDA_X,LDA_C_VWN", "LDA", 1980, "Vosko, Wilk & Nusair, Can. J. Phys. 58, 1200 (1980)"),
    ("SPZ81", "LDA_X,LDA_C_PZ", "LDA", 1981, "Perdew & Zunger, Phys. Rev. B 23, 5048 (1981)"),
    ("SPW92", "LDA_X,LDA_C_PW", "LDA", 1992, "Perdew & Wang, Phys. Rev. B 45, 13244 (1992)"),
    ("SChachiyo", "LDA_X,LDA_C_CHACHIYO", "LDA", 2016, "Chachiyo, J. Chem. Phys. 145, 021101 (2016)"),
    # ---------------------------------------------------------------- rung 2: GGA
    ("BP86", "GGA_X_B88,GGA_C_P86", "GGA", 1988, "Becke, PRA 38, 3098 (1988); Perdew, PRB 33, 8822 (1986)"),
    ("BLYP", "GGA_X_B88,GGA_C_LYP", "GGA", 1988, "Becke 1988; Lee, Yang & Parr, PRB 37, 785 (1988)"),
    ("PW91", "GGA_X_PW91,GGA_C_PW91", "GGA", 1991, "Perdew et al., PRB 46, 6671 (1992)"),
    ("PBE", "GGA_X_PBE,GGA_C_PBE", "GGA", 1996, "Perdew, Burke & Ernzerhof, PRL 77, 3865 (1996)"),
    ("revPBE", "GGA_X_PBE_R,GGA_C_PBE", "GGA", 1998, "Zhang & Yang, PRL 80, 890 (1998)"),
    ("mPWPW91", "GGA_X_MPW91,GGA_C_PW91", "GGA", 1998, "Adamo & Barone, J. Chem. Phys. 108, 664 (1998)"),
    ("HCTH93", "GGA_XC_HCTH_93", "GGA", 1998, "Hamprecht, Cohen, Tozer & Handy, JCP 109, 6264 (1998)"),
    ("RPBE", "GGA_X_RPBE,GGA_C_PBE", "GGA", 1999, "Hammer, Hansen & Norskov, PRB 59, 7413 (1999)"),
    ("HCTH120", "GGA_XC_HCTH_120", "GGA", 2000, "Boese, Doltsinis, Handy & Sprik, JCP 112, 1670 (2000)"),
    ("HCTH407", "GGA_XC_HCTH_407", "GGA", 2001, "Boese & Handy, JCP 114, 5497 (2001)"),
    ("OLYP", "GGA_X_OPTX,GGA_C_LYP", "GGA", 2001, "Handy & Cohen, Mol. Phys. 99, 403 (2001)"),
    ("KT2", "GGA_XC_KT2", "GGA", 2003, "Keal & Tozer, JCP 119, 3015 (2003)"),
    ("XLYP", "GGA_XC_XLYP", "GGA", 2004, "Xu & Goddard, PNAS 101, 2673 (2004)"),
    ("AM05", "GGA_X_AM05,GGA_C_AM05", "GGA", 2005, "Armiento & Mattsson, PRB 72, 085108 (2005)"),
    ("B97-D", "GGA_XC_B97_D", "GGA", 2006, "Grimme, J. Comput. Chem. 27, 1787 (2006) (without the D term)"),
    ("PBEsol", "GGA_X_PBE_SOL,GGA_C_PBE_SOL", "GGA", 2008, "Perdew et al., PRL 100, 136406 (2008)"),
    ("SOGGA11", "GGA_X_SOGGA11,GGA_C_SOGGA11", "GGA", 2011, "Peverati, Zhao & Truhlar, JPCL 2, 1991 (2011)"),
    ("N12", "GGA_X_N12,GGA_C_N12", "GGA", 2012, "Peverati & Truhlar, JCTC 8, 2310 (2012)"),
    ("GAM", "GGA_X_GAM,GGA_C_GAM", "GGA", 2015, "Yu, Zhang & Truhlar, PCCP 17, 12146 (2015)"),
    ("SG4", "GGA_X_SG4,GGA_C_SG4", "GGA", 2016, "Constantin et al., PRB 93, 045126 (2016)"),
    ("HLE16", "GGA_XC_HLE16", "GGA", 2017, "Verma & Truhlar, JPCL 8, 380 (2017)"),
    ("Chachiyo-GGA", "GGA_X_CHACHIYO,GGA_C_CHACHIYO", "GGA", 2020, "Chachiyo & Chachiyo, Molecules 25, 3485 (2020)"),
    # ---------------------------------------------------------------- rung 3: meta-GGA
    ("PKZB", "MGGA_X_PKZB,MGGA_C_PKZB", "meta-GGA", 1999, "Perdew, Kurth, Zupan & Blaha, PRL 82, 2544 (1999)"),
    ("tHCTH", "MGGA_X_TAU_HCTH,GGA_C_TAU_HCTH", "meta-GGA", 2002, "Boese & Handy, JCP 116, 9559 (2002)"),
    ("TPSS", "MGGA_X_TPSS,MGGA_C_TPSS", "meta-GGA", 2003, "Tao, Perdew, Staroverov & Scuseria, PRL 91, 146401 (2003)"),
    ("M06-L", "MGGA_X_M06_L,MGGA_C_M06_L", "meta-GGA", 2006, "Zhao & Truhlar, JCP 125, 194101 (2006)"),
    ("revTPSS", "MGGA_X_REVTPSS,MGGA_C_REVTPSS", "meta-GGA", 2009, "Perdew et al., PRL 103, 026403 (2009)"),
    ("M11-L", "MGGA_X_M11_L,MGGA_C_M11_L", "meta-GGA", 2012, "Peverati & Truhlar, JPCL 3, 117 (2012)"),
    ("MN12-L", "MGGA_X_MN12_L,MGGA_C_MN12_L", "meta-GGA", 2012, "Peverati & Truhlar, PCCP 14, 13171 (2012)"),
    ("MS2", "MGGA_X_MS2,GGA_C_REGTPSS", "meta-GGA", 2013, "Sun et al., JCP 138, 044113 (2013)"),
    ("SCAN", "MGGA_X_SCAN,MGGA_C_SCAN", "meta-GGA", 2015, "Sun, Ruzsinszky & Perdew, PRL 115, 036402 (2015)"),
    ("MVS", "MGGA_X_MVS,GGA_C_REGTPSS", "meta-GGA", 2015, "Sun, Perdew & Ruzsinszky, PNAS 112, 685 (2015)"),
    ("B97M-V", "MGGA_XC_B97M_V", "meta-GGA", 2015, "Mardirossian & Head-Gordon, JCP 142, 074111 (2015)"),
    ("MN15-L", "MGGA_X_MN15_L,MGGA_C_MN15_L", "meta-GGA", 2016, "Yu, He & Truhlar, JCTC 12, 1280 (2016)"),
    ("TM", "MGGA_X_TM,MGGA_C_TM", "meta-GGA", 2016, "Tao & Mo, PRL 117, 073001 (2016)"),
    ("revM06-L", "MGGA_X_REVM06_L,MGGA_C_REVM06_L", "meta-GGA", 2017, "Wang, Jin, Yu, He & Truhlar, PNAS 114, 8487 (2017)"),
    ("HLE17", "MGGA_XC_HLE17", "meta-GGA", 2017, "Verma & Truhlar, JPCC 121, 7144 (2017)"),
    ("revSCAN", "MGGA_X_REVSCAN,MGGA_C_REVSCAN", "meta-GGA", 2018, "Mezei, Csonka & Kallay, JCTC 14, 2469 (2018)"),
    ("TASK", "MGGA_X_TASK,LDA_C_PW", "meta-GGA", 2019, "Aschebrock & Kummel, PRR 1, 033082 (2019)"),
    ("rSCAN", "MGGA_X_RSCAN,MGGA_C_RSCAN", "meta-GGA", 2019, "Bartok & Yates, JCP 150, 161101 (2019)"),
    ("r2SCAN", "MGGA_X_R2SCAN,MGGA_C_R2SCAN", "meta-GGA", 2020, "Furness et al., JPCL 11, 8208 (2020)"),
    # ---------------------------------------------------------------- rung 4: global hybrid GGA
    ("BHandHLYP", "HYB_GGA_XC_BHANDHLYP", "hybrid", 1993, "Becke, JCP 98, 1372 (1993)"),
    ("B3PW91", "HYB_GGA_XC_B3PW91", "hybrid", 1993, "Becke, JCP 98, 5648 (1993)"),
    ("B3P86", "HYB_GGA_XC_B3P86", "hybrid", 1993, "Becke 1993; Perdew 1986"),
    ("B3LYP", "HYB_GGA_XC_B3LYP", "hybrid", 1994, "Stephens, Devlin, Chabalowski & Frisch, JPC 98, 11623 (1994)"),
    ("B1LYP", "HYB_GGA_XC_B1LYP", "hybrid", 1997, "Adamo & Barone, CPL 274, 242 (1997)"),
    ("mPW1PW91", "HYB_GGA_XC_MPW1PW", "hybrid", 1998, "Adamo & Barone, JCP 108, 664 (1998)"),
    ("B97-1", "HYB_GGA_XC_B97_1", "hybrid", 1998, "Hamprecht, Cohen, Tozer & Handy, JCP 109, 6264 (1998)"),
    ("PBE0", "HYB_GGA_XC_PBEH", "hybrid", 1999, "Adamo & Barone, JCP 110, 6158 (1999)"),
    ("mPW1K", "HYB_GGA_XC_MPW1K", "hybrid", 2000, "Lynch, Fast, Harris & Truhlar, JPCA 104, 4811 (2000)"),
    ("B97-2", "HYB_GGA_XC_B97_2", "hybrid", 2001, "Wilson, Bradley & Tozer, JCP 115, 9233 (2001)"),
    ("O3LYP", "HYB_GGA_XC_O3LYP", "hybrid", 2001, "Cohen & Handy, Mol. Phys. 99, 607 (2001)"),
    ("X3LYP", "HYB_GGA_XC_X3LYP", "hybrid", 2004, "Xu & Goddard, PNAS 101, 2673 (2004)"),
    ("B97-3", "HYB_GGA_XC_B97_3", "hybrid", 2005, "Keal & Tozer, JCP 123, 121103 (2005)"),
    ("SOGGA11-X", "HYB_GGA_X_SOGGA11_X,GGA_C_SOGGA11_X", "hybrid", 2011, "Peverati & Truhlar, JCP 135, 191102 (2011)"),
    ("PBE0-1/3", "HYB_GGA_XC_PBE0_13", "hybrid", 2012, "Cortona, JCP 136, 086101 (2012)"),
    ("revB3LYP", "HYB_GGA_XC_REVB3LYP", "hybrid", 2013, "Lu, Zhang & Zhang, JCP 139, 114107 (2013)"),
    ("APBE0", "HYB_GGA_XC_APBE0", "hybrid", 2014, "Fabiano, Constantin, Cortona & Della Sala, JCTC 11, 122 (2015)"),
    # ---------------------------------------------------------------- rung 4: global hybrid meta-GGA
    ("B1B95", "HYB_MGGA_XC_B88B95", "hybrid meta-GGA", 1996, "Becke, JCP 104, 1040 (1996)"),
    ("TPSSh", "HYB_MGGA_XC_TPSSH", "hybrid meta-GGA", 2003, "Staroverov, Scuseria, Tao & Perdew, JCP 119, 12129 (2003)"),
    ("BB1K", "HYB_MGGA_XC_BB1K", "hybrid meta-GGA", 2004, "Zhao, Lynch & Truhlar, JPCA 108, 2715 (2004)"),
    ("MPW1B95", "HYB_MGGA_XC_MPW1B95", "hybrid meta-GGA", 2004, "Zhao & Truhlar, JPCA 108, 6908 (2004)"),
    ("MPWB1K", "HYB_MGGA_XC_MPWB1K", "hybrid meta-GGA", 2004, "Zhao & Truhlar, JPCA 108, 6908 (2004)"),
    ("BMK", "HYB_MGGA_X_BMK,GGA_C_BMK", "hybrid meta-GGA", 2004, "Boese & Martin, JCP 121, 3405 (2004)"),
    ("PW6B95", "HYB_MGGA_XC_PW6B95", "hybrid meta-GGA", 2005, "Zhao & Truhlar, JPCA 109, 5656 (2005)"),
    ("PWB6K", "HYB_MGGA_XC_PWB6K", "hybrid meta-GGA", 2005, "Zhao & Truhlar, JPCA 109, 5656 (2005)"),
    ("M05", "HYB_MGGA_X_M05,MGGA_C_M05", "hybrid meta-GGA", 2005, "Zhao, Schultz & Truhlar, JCP 123, 161103 (2005)"),
    ("M05-2X", "HYB_MGGA_X_M05_2X,MGGA_C_M05_2X", "hybrid meta-GGA", 2006, "Zhao, Schultz & Truhlar, JCTC 2, 364 (2006)"),
    ("M06-HF", "HYB_MGGA_X_M06_HF,MGGA_C_M06_HF", "hybrid meta-GGA", 2006, "Zhao & Truhlar, JPCA 110, 13126 (2006)"),
    ("M06", "HYB_MGGA_X_M06,MGGA_C_M06", "hybrid meta-GGA", 2008, "Zhao & Truhlar, TCA 120, 215 (2008)"),
    ("M06-2X", "HYB_MGGA_X_M06_2X,MGGA_C_M06_2X", "hybrid meta-GGA", 2008, "Zhao & Truhlar, TCA 120, 215 (2008)"),
    ("M08-HX", "HYB_MGGA_X_M08_HX,MGGA_C_M08_HX", "hybrid meta-GGA", 2008, "Zhao & Truhlar, JCTC 4, 1849 (2008)"),
    ("revTPSSh", "HYB_MGGA_XC_REVTPSSH", "hybrid meta-GGA", 2010, "Csonka et al., JCTC 6, 3688 (2010)"),
    ("MN15", "HYB_MGGA_X_MN15,MGGA_C_MN15", "hybrid meta-GGA", 2016, "Yu, He & Truhlar, Chem. Sci. 7, 5032 (2016)"),
    ("SCAN0", "HYB_MGGA_X_SCAN0,MGGA_C_SCAN", "hybrid meta-GGA", 2016, "Hui & Chai, JCP 144, 044114 (2016)"),
    ("revM06", "HYB_MGGA_X_REVM06,MGGA_C_REVM06", "hybrid meta-GGA", 2018, "Wang, Verma, Jin, Truhlar & He, PNAS 115, 10257 (2018)"),
    ("r2SCAN0", "HYB_MGGA_XC_R2SCAN0", "hybrid meta-GGA", 2022, "Bursch, Neugebauer, Ehlert & Grimme, JCP 156, 134105 (2022)"),
    # ---------------------------------------------------------------- rung 4: range-separated hybrids
    ("LC-BLYP", "HYB_GGA_XC_LC_BLYP", "range-separated", 2001, "Iikura, Tsuneda, Yanai & Hirao, JCP 115, 3540 (2001)"),
    ("CAM-B3LYP", "HYB_GGA_XC_CAM_B3LYP", "range-separated", 2004, "Yanai, Tew & Handy, CPL 393, 51 (2004)"),
    ("HSE06", "HYB_GGA_XC_HSE06", "range-separated", 2006, "Krukau, Vydrov, Izmaylov & Scuseria, JCP 125, 224106 (2006)"),
    ("LC-wPBE", "HYB_GGA_XC_LC_WPBE", "range-separated", 2006, "Vydrov & Scuseria, JCP 125, 234109 (2006)"),
    ("wB97", "HYB_GGA_XC_WB97", "range-separated", 2008, "Chai & Head-Gordon, JCP 128, 084106 (2008)"),
    ("wB97X", "HYB_GGA_XC_WB97X", "range-separated", 2008, "Chai & Head-Gordon, JCP 128, 084106 (2008)"),
    ("wB97X-D", "HYB_GGA_XC_WB97X_D", "range-separated", 2008, "Chai & Head-Gordon, PCCP 10, 6615 (2008) (without the D term)"),
    ("LRC-wPBEh", "HYB_GGA_XC_LRC_WPBEH", "range-separated", 2009, "Rohrdanz, Martins & Herbert, JCP 130, 054112 (2009)"),
    ("M11", "HYB_MGGA_X_M11,MGGA_C_M11", "range-separated", 2011, "Peverati & Truhlar, JPCL 2, 2810 (2011)"),
    ("MN12-SX", "HYB_MGGA_X_MN12_SX,MGGA_C_MN12_SX", "range-separated", 2012, "Peverati & Truhlar, PCCP 14, 16187 (2012)"),
    ("N12-SX", "HYB_GGA_X_N12_SX,GGA_C_N12_SX", "range-separated", 2012, "Peverati & Truhlar, PCCP 14, 16187 (2012)"),
    ("wB97X-V", "HYB_GGA_XC_WB97X_V", "range-separated", 2014, "Mardirossian & Head-Gordon, PCCP 16, 9904 (2014)"),
    ("wB97M-V", "HYB_MGGA_XC_WB97M_V", "range-separated", 2016, "Mardirossian & Head-Gordon, JCP 144, 214110 (2016)"),
    ("CAM-QTP-01", "HYB_GGA_XC_CAM_QTP_01", "range-separated", 2016, "Jin & Bartlett, JCP 145, 034107 (2016)"),
    ("revM11", "HYB_MGGA_X_REVM11,MGGA_C_REVM11", "range-separated", 2019, "Verma, Wang & Truhlar, JPCL 10, 2963 (2019)"),
]


# Empirical dispersion on top of a functional of the list (catrina-scf --dispersion MODEL --dispersion-xc NAME):
# (id, base functional id, model, parameter set of simple-dftd3/dftd4, year, reference). The dispersion energy
# depends on the geometry only: it changes the energies of the curves, not the density.
DISPERSION = [
    ("BLYP-D3(BJ)", "BLYP", "d3bj", "blyp", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("BP86-D3(BJ)", "BP86", "d3bj", "bp86", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("PBE-D3(BJ)", "PBE", "d3bj", "pbe", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("revPBE-D3(BJ)", "revPBE", "d3bj", "revpbe", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("B97-D3(BJ)", "B97-D", "d3bj", "b97d", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("TPSS-D3(BJ)", "TPSS", "d3bj", "tpss", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("M06-L-D3(0)", "M06-L", "d3zero", "m06l", 2010, "Grimme, Antony, Ehrlich & Krieg, JCP 132, 154104 (2010)"),
    ("SCAN-D3(BJ)", "SCAN", "d3bj", "scan", 2016, "Brandenburg et al., PRB 94, 115144 (2016)"),
    ("r2SCAN-D4", "r2SCAN", "d4", "r2scan", 2021, "Ehlert et al., JCP 154, 061101 (2021)"),
    ("B3LYP-D3(BJ)", "B3LYP", "d3bj", "b3lyp", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("B3LYP-D4", "B3LYP", "d4", "b3lyp", 2019, "Caldeweyher et al., JCP 150, 154122 (2019)"),
    ("PBE0-D3(BJ)", "PBE0", "d3bj", "pbe0", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("PBE0-D4", "PBE0", "d4", "pbe0", 2019, "Caldeweyher et al., JCP 150, 154122 (2019)"),
    ("TPSSh-D3(BJ)", "TPSSh", "d3bj", "tpssh", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("PW6B95-D3(BJ)", "PW6B95", "d3bj", "pw6b95", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("M06-2X-D3(0)", "M06-2X", "d3zero", "m062x", 2010, "Grimme, Antony, Ehrlich & Krieg, JCP 132, 154104 (2010)"),
    ("CAM-B3LYP-D3(BJ)", "CAM-B3LYP", "d3bj", "camb3lyp", 2011, "Goerigk & Grimme, PCCP 13, 6670 (2011)"),
    ("HSE06-D3(BJ)", "HSE06", "d3bj", "hse06", 2011, "Grimme, Ehrlich & Goerigk, JCC 32, 1456 (2011)"),
    ("wB97X+D3(BJ)", "wB97X", "d3bj", "wb97x", 2018, "Najibi & Goerigk, JCTC 14, 5725 (2018)"),
    ("r2SCAN0-D4", "r2SCAN0", "d4", "r2scan0", 2022, "Bursch, Neugebauer, Ehlert & Grimme, JCP 156, 134105 (2022)"),
]


def functionals():
    base = [{"id": f[0], "xc": f[1], "rung": f[2], "year": f[3], "reference": f[4], "disp": None, "disp_xc": None}
            for f in FUNCTIONALS]
    idx = {b["id"]: b for b in base}
    for did, bid, model, dxc, year, ref in DISPERSION:
        b = idx[bid]
        base.append({"id": did, "xc": b["xc"], "rung": b["rung"] + " + dispersion", "year": year,
                     "reference": b["reference"] + "; dispersion: " + ref, "disp": model, "disp_xc": dxc})
    return base


def by_id(fid):
    for f in functionals():
        if f["id"] == fid:
            return f
    raise KeyError(fid)


def slug(fid):
    return fid.replace("/", "_").replace("(", "").replace(")", "")


if __name__ == "__main__":
    fs = functionals()
    print(len(fs), "functionals")
    for f in fs:
        print("%-14s %-18s %4d  %s" % (f["id"], f["rung"], f["year"], f["xc"]))
