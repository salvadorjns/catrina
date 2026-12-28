"""Mexican scientists honoured by the calaveritas of the CATRINA splash screen.

One record per line:  name | field | contribution or recognition | source code
Source codes (how each record was obtained, December 2026):
  P  Premio Nacional de Ciencias (y Artes), Ciencias Físico-Matemáticas y Naturales or Tecnología, Innovación y
     Diseño: year and discipline from the list published by the Universidad Veracruzana ("Premio Nacional de
     Ciencias y Artes, 70 años"), Wikipedia/Wikiwand and the SEP/UNAM announcements 2018-2023.
  E  Investigadora/investigador nacional emérito (SNII padrón, snii.org) or emeritus pages of UNAM and INSP.
  W  Biography in Wikipedia (seen while building the list).
  C  Curated by the CATRINA authors from general knowledge (field-level description); corrections welcome.
Several people were born abroad and built their scientific careers in Mexico; they are included because their
work is part of Mexican science.
"""
from __future__ import annotations

_DATA = """
Maximiliano Ruiz Castañeda|bacteriología e inmunología|vacuna contra la brucelosis; Premio Nacional de Ciencias 1948|P
Nabor Carrillo Flores|mecánica de suelos|hundimiento de la Ciudad de México; Premio Nacional 1957|P
Manuel Sandoval Vallarta|física|rayos cósmicos y efecto de latitud; Premio Nacional 1959|P
Ignacio Chávez Sánchez|cardiología|fundador del Instituto Nacional de Cardiología; Premio Nacional 1961|P
Guillermo Haro Barraza|astronomía|objetos Herbig-Haro y estrellas ráfaga; Premio Nacional 1963|P
Ignacio González Guzmán|hematología y citología|Premio Nacional de Ciencias 1964|P
Arturo Rosenblueth Stearns|fisiología|cibernética y fisiología del sistema nervioso; Premio Nacional 1966|P
José Adem Chahín|matemáticas|operaciones cohomológicas de Adem; Premio Nacional 1967|P
Marcos Moshinsky Borodiansky|física|mecánica cuántica y física nuclear; Premio Nacional 1968|P
Salvador Zubirán Anchondo|medicina y nutrición|fundador del Instituto Nacional de la Nutrición; Premio Nacional 1968|P
Fernando Alba Andrade|física nuclear|Premio Nacional de Ciencias 1969|P
Carlos Graef Fernández|física|teoría de la gravitación de Birkhoff; Premio Nacional 1970|P
Jesús Romo Armería|química de productos naturales|esteroides de plantas mexicanas; Premio Nacional 1971|P
Isaac Costero Tudanca|patología|Premio Nacional de Ciencias 1972|P
Antonio González Ochoa|micología médica|Premio Nacional de Ciencias 1972|P
Luis Sánchez Medal|hematología|Premio Nacional de Ciencias 1972|P
Carlos Casas Campillo|química bacteriológica|microbiología industrial; Premio Nacional 1973|P
Ruy Pérez Tamayo|patología|biología celular y divulgación; Premio Nacional 1974|P
Emilio Rosenblueth Deutsch|ingeniería sísmica|Premio Nacional de Ciencias 1974|P
Arcadio Poveda Ricalde|astronomía|dinámica estelar; Premio Nacional 1975|P
Joaquín Cravioto Muñoz|nutrición|desnutrición y desarrollo infantil; Premio Nacional 1975|P
Guillermo Massieu Helguera|bioquímica y neurobiología|Premio Nacional de Ciencias 1975|P
Julián Adem Chahín|geofísica|modelo termodinámico del clima; Premio Nacional 1976|P
Samuel Gitler Hammer|matemáticas|topología algebraica; Premio Nacional 1976|P
Ismael Herrera Revilla|física matemática|modelación de acuíferos; Premio Nacional 1976|P
Jorge Cerbón Solórzano|bioquímica|Premio Nacional de Ciencias 1977|P
Rafael Méndez Martínez|cardiología y farmacología|Premio Nacional de Ciencias 1978|P
Pablo Rudomin Zevnovaty|neurofisiología|médula espinal; Premio Nacional 1979|P
Guillermo Soberón Acevedo|bioquímica y salud|Premio Nacional de Ciencias 1980|P
Manuel Peimbert Sierra|astrofísica|helio primordial y nebulosas; Premio Nacional 1981|P
Bernardo Sepúlveda Gutiérrez|gastroenterología|amibiasis; Premio Nacional 1982|P
Octavio Novaro Peñalosa|física|catálisis y química cuántica; Premio Nacional 1983|P
José Ruiz Herrera|microbiología|pared celular de hongos; Premio Nacional 1984|P
Marcos Rojkind Matlyuk|bioquímica|fibrosis hepática; Premio Nacional 1985|P
Adolfo Martínez Palomo|biología celular|Entamoeba histolytica; Premio Nacional 1986|P
René Drucker Colín|fisiología|neurobiología del sueño; Premio Nacional 1987|P
Ignacio Madrazo Navarro|neurología|Premio Nacional de Ciencias 1987|P
Leopoldo García-Colín Scherer|física|termodinámica irreversible; Premio Nacional 1988|P
José Sarukhán Kermez|ecología|ecología de poblaciones vegetales, CONABIO; Premio Nacional 1990|P
Pedro Joseph-Nathan|química orgánica|resonancia magnética de productos naturales; Premio Nacional 1991|P
Miguel José Yacamán|física del estado sólido|nanopartículas y microscopía; Premio Nacional 1991|P
Francisco Bolívar Zapata|biotecnología|ingeniería genética, insulina recombinante; Premio Nacional 1992|P
Hugo Aréchiga Urtuzuástegui|neurobiología|ritmos circadianos; Premio Nacional 1992|P
Luis Felipe Rodríguez Jorge|radioastronomía|chorros de estrellas jóvenes; Premio Nacional 1993|P
Jorge Flores Valdés|física|física nuclear y caos cuántico; Premio Nacional 1994|P
Rafael Palacios de la Lama|biología molecular|genomas de Rhizobium; Premio Nacional 1994|P
Marcelino Cereijido Mattioli|biología celular|epitelios transportadores; Premio Nacional 1995|P
Cinna Lomnitz Aronsfrau|sismología|Premio Nacional de Ciencias 1995|P
Lourival Possani Postay|bioquímica|toxinas de alacrán; Premio Nacional 1995|P
Flavio Mena Jara|neuroendocrinología|Premio Nacional de Ciencias 1996|P
José Luis Morán López|física|ciencia de materiales; Premio Nacional 1996|P
Jesús Adolfo García Sáinz|fisiología celular|receptores hormonales; Premio Nacional 1997|P
Eusebio Juaristi Cosío|química orgánica|estereoquímica y síntesis asimétrica; Premio Nacional 1998|P
Octavio Obregón Díaz|física|cosmología cuántica; Premio Nacional 1999|P
Augusto Fernández Guardiola|neurofisiología|Premio Nacional de Ciencias 1999|P
Jorge Aceves Ruiz|neurofisiología|Premio Nacional de Ciencias 2000|P
Ranulfo Romo Trujillo|neurociencias|bases neuronales de la decisión; Premio Nacional 2000|P
Onésimo Hernández Lerma|matemáticas|control estocástico; Premio Nacional 2001|P
Herminia Pasantes Ordóñez|neurobiología|taurina en el cerebro; Premio Nacional 2001|P
Julio Sotelo Morales|neurología|neurocisticercosis; Premio Nacional 2001|P
Luis de la Peña Auerbach|física|electrodinámica estocástica; Premio Nacional 2002|P
Luis Herrera Estrella|biología molecular de plantas|plantas transgénicas; Premio Nacional 2002|P
Ricardo Tapia Ibargüengoytia|neurociencias|neurotransmisión y neurodegeneración; Premio Nacional 2002|P
Jorge Cantó Illa|astronomía|flujos estelares; Premio Nacional 2003|P
Rubén Lisker Yourkowitsky|genética médica|Premio Nacional de Ciencias 2003|P
Thomas Seligman Schurch|física|caos cuántico; Premio Nacional 2003|P
Alejandro Frank Hoeflich|física|física nuclear y molecular, ciencias de la complejidad; Premio Nacional 2004|P
Armando Gómez Puyou|bioquímica|bioenergética; Premio Nacional 2004|P
José Antonio de la Peña Mena|matemáticas|teoría de representaciones de álgebras; Premio Nacional 2005|P
Shri Krishna Singh|sismología|sismos de subducción en México; Premio Nacional 2005|P
Juan Ramón de la Fuente Ramírez|medicina y psiquiatría|Premio Nacional de Ciencias 2006|P
Carlos Beyer Flores|biología de la reproducción|Premio Nacional de Ciencias 2007|P
Guillermo Ruiz-Palacios y Santos|infectología|rotavirus y diarreas infantiles; Premio Nacional 2007|P
Silvia Torres Castilleja|astronomía|abundancias químicas de nebulosas; Premio Nacional 2007|P
Edmundo García Moya|botánica y agronomía|Premio Nacional de Ciencias 2008|P
Alberto Robledo Nieto|física estadística|Premio Nacional de Ciencias 2008|P
Moisés Selman Lama|neumología|fibrosis pulmonar; Premio Nacional 2008|P
Alberto Darszon Israel|bioquímica|canales iónicos del espermatozoide; Premio Nacional 2009|P
Jaime Urrutia Fucugauchi|geofísica|cráter de Chicxulub; Premio Nacional 2009|P
Gerardo Gamba Ayala|nefrología|transportadores renales de sal; Premio Nacional 2010|P
Marcelo Lozada y Cassou|física|mecánica estadística de fluidos; Premio Nacional 2010|P
Julio Collado-Vides|bioinformática|regulación genética de E. coli; Premio Nacional 2011|P
Rubén Gerardo Barrera Pérez|física|óptica de materiales; Premio Nacional 2012|P
Carlos Artemio Coello Coello|computación|optimización evolutiva multiobjetivo; Premio Nacional 2012|P
Susana Lizano Soberón|astrofísica|formación estelar; Premio Nacional 2012|P
Federico Bermúdez Rattoni|neurociencias|memoria; Premio Nacional 2013|P
Magdaleno Medina Noyola|física|teoría de líquidos y vidrios; Premio Nacional 2013|P
Carlos Federico Arias Ortiz|virología|rotavirus; Premio Nacional 2014|P
Mauricio Hernández Ávila|epidemiología|salud pública; Premio Nacional 2014|P
Jorge Alcocer Varela|reumatología e inmunología|Premio Nacional de Ciencias 2015|P
Fernando del Río Haza|física|termodinámica de fluidos; Premio Nacional 2015|P
Cecilia Noguez Garrido|física|nanopartículas y plasmónica; Premio Nacional 2016|P
David Kershenobich Stalnikowitz|hepatología|Premio Nacional de Ciencias 2016|P
María Elena Álvarez-Buylla Roces|genética del desarrollo|maíces nativos; Premio Nacional 2017|P
Carlos Alberto Aguilar Salinas|endocrinología|diabetes y lípidos; Premio Nacional 2018|P
Mónica Clapp Jiménez|matemáticas|ecuaciones diferenciales parciales; Premio Nacional 2018|P
Juan Ángel Rivera Dommarco|nutrición|salud pública; Premio Nacional de Ciencias 2020|P
Lena Ruiz Azuara|química bioinorgánica|casiopeínas contra el cáncer; Premio Nacional 2021|P
Santiago Verjovsky Solá|matemáticas|sistemas dinámicos y foliaciones; Premio Nacional 2021|P
Roberto Escudero Derat|física|superconductividad; Premio Nacional 2022|P
Annie Pardo Cemo|biología celular|fibrosis pulmonar; Premio Nacional 2022|P
Alfredo Herrera Estrella|genómica|hongos y control biológico; Premio Nacional 2023|P
Reinaldo Pérez Rayón|arquitectura|Premio Nacional, Tecnología y Diseño 1976|P
Wenceslao X. López Martín del Campo|ingeniería química|Premio Nacional, Tecnología y Diseño 1976|P
Francisco Rafael del Valle Canseco|química|Premio Nacional, Tecnología y Diseño 1977|P
Juan Celada Salmón|ingeniería|reducción directa del hierro (proceso HyL); Premio Nacional 1979|P
Marcos Mazari Menzer|física nuclear|Premio Nacional, Tecnología y Diseño 1980|P
Luis Esteva Maraboto|ingeniería sísmica|riesgo sísmico; Premio Nacional 1981|P
Raúl J. Marsal Córdoba|geotecnia|presas de tierra y enrocamiento; Premio Nacional 1982|P
José Antonio Ruiz de la Herrán|ingeniería mecánica|telescopios y divulgación; Premio Nacional 1983|P
Jorge Suárez Díaz|ingeniería|Premio Nacional, Tecnología y Diseño 1984|P
José Luis Sánchez Bribiesca|ingeniería hidráulica|Premio Nacional, Tecnología y Diseño 1985|P
Daniel Malacara Hernández|óptica|pruebas ópticas; Premio Nacional 1986|P
Enrique Hong Chong|farmacología|Premio Nacional, Tecnología y Diseño 1987|P
Mayra de la Torre Martínez|biotecnología|Premio Nacional, Tecnología y Diseño 1988|P
Juan Milton Garduño|computación|Premio Nacional, Tecnología y Diseño 1990|P
Daniel Reséndiz Núñez|ingeniería civil|geotecnia; Premio Nacional 1990|P
Roberto Meli Piralla|ingeniería sísmica|estructuras de mampostería; Premio Nacional 1991|P
Octavio Paredes López|biotecnología de alimentos|amaranto; Premio Nacional 1991|P
Lorenzo Martínez Gómez|ingeniería de materiales|recubrimientos; Premio Nacional 1992|P
Gabriel Torres Villaseñor|metalurgia|aleación Zinalco; Premio Nacional 1992|P
José Ricardo Gómez Romero|química|Premio Nacional, Tecnología y Diseño 1993|P
Francisco José Sánchez Sesma|ingeniería sísmica|propagación de ondas; Premio Nacional 1994|P
Juan Vázquez Lombera|diseño mecánico|Premio Nacional, Tecnología y Diseño 1994|P
Alfredo Sánchez Marroquín|biotecnología|Premio Nacional, Tecnología y Diseño 1995|P
María Luisa Ortega Delgado|agronomía|Premio Nacional, Tecnología y Diseño 1996|P
Adolfo Guzmán Arenas|computación|visión por computadora; Premio Nacional 1996|P
Baltasar Mena Iniesta|reología|Premio Nacional, Tecnología y Diseño 1997|P
Feliciano Sánchez Sinencio|física|física atómica y molecular; Premio Nacional 1997|P
Jesús González Hernández|ingeniería de materiales|Premio Nacional, Tecnología y Diseño 1999|P
Alfonso Larqué Saavedra|fisiología vegetal|ácido salicílico en cultivos; Premio Nacional 2000|P
Filiberto Vázquez Dávila|ingeniería bioquímica|Premio Nacional, Tecnología y Diseño 2001|P
Alexander Balankin|ingeniería de materiales|fractales en materiales; Premio Nacional 2002|P
Agustín López Munguía Canales|biotecnología|enzimas; Premio Nacional 2003|P
Octavio Manero Brito|ingeniería química|reología de polímeros; Premio Nacional 2003|P
Leonardo Ríos Guerrero|polímeros|Premio Nacional, Tecnología y Diseño 2003|P
Héctor Mario Gómez Galvarriato|tecnología química|Premio Nacional, Tecnología y Diseño 2004|P
Martín Hernández Luna|ingeniería química|Premio Nacional, Tecnología y Diseño 2004|P
Arturo Menchaca Rocha|física|física atómica y molecular; Premio Nacional 2004|P
Alejandro Alagón Cano|biotecnología biomédica|antivenenos; Premio Nacional 2005|P
Fernando Samaniego Verduzco|ingeniería petrolera|Premio Nacional, Tecnología y Diseño 2006|P
Miguel Pedro Romo Organista|mecánica de suelos|Premio Nacional, Tecnología y Diseño 2007|P
María de los Ángeles Valdés Ramírez|microbiología|Premio Nacional, Tecnología y Diseño 2008|P
Blanca Elena Jiménez Cisneros|ingeniería ambiental|agua y saneamiento; Premio Nacional 2009|P
José Luis Leyva Montiel|electrónica|diseño de semiconductores; Premio Nacional 2009|P
Sergio Revah Moiseev|ingeniería química|biofiltración; Premio Nacional 2010|P
Raúl Gerardo Quintero Flores|ingeniería mecánica|Premio Nacional, Tecnología y Diseño 2011|P
Sergio Antonio Estrada Parra|inmunología|factor de transferencia; Premio Nacional 2012|P
Martín Aluja Schuneman Hofer|agroecología|moscas de la fruta; Premio Nacional 2013|P
José Mauricio López Romero|metrología|Premio Nacional, Tecnología y Diseño 2014|P
Raúl Rojas González|computación|redes neuronales y autos autónomos; Premio Nacional 2015|P
Enrique Galindo Fentanes|biotecnología|bioprocesos; Premio Nacional 2015|P
Luis Enrique Sucar Succar|inteligencia artificial|modelos gráficos probabilistas; Premio Nacional 2016|P
Emilio Sacristán Rock|ingeniería biomédica|corazón artificial; Premio Nacional 2017|P
Ricardo Chicurel Uziel|mecánica aplicada|Premio Nacional, Tecnología y Diseño 2018|P
Leticia Myriam Torres Guerra|química de materiales|fotocatálisis; Premio Nacional 2018|P
Edda Lydia Sciutto Conde|inmunología|vacuna contra la cisticercosis porcina; Premio Nacional 2022|P
Gustavo Mora Aguilera|fitopatología|epidemiología de plagas; Premio Nacional 2022|P
Rafael Vázquez Duhalt|nanobiotecnología|biocatálisis; Premio Nacional 2023|P
Mario Molina Pasquel y Henríquez|química atmosférica|capa de ozono y CFC; Premio Nobel de Química 1995|W
Luis Ernesto Miramontes Cárdenas|química|síntesis de la noretisterona (anticonceptivo oral)|W
Guillermo González Camarena|ingeniería eléctrica|sistema de televisión a color|C
Rodolfo Neri Vela|ingeniería|primer astronauta mexicano|C
Alfonso L. Herrera|biología|plasmogenia, pionero del estudio del origen de la vida|W
Isaac Ochoterena|biología|botánica y Sociedad Mexicana de Biología|W
Fernando Ocaranza Carmona|fisiología|Sociedad Mexicana de Biología|W
Helia Bravo Hollis|botánica|cactáceas de México; primera bióloga titulada del país|C
Matilde Montoya|medicina|primera médica titulada de México|C
Columba Rivera Osorio|medicina|pionera de la medicina en México|C
Faustino Miranda|botánica|vegetación de Chiapas y Jardín Botánico de la UNAM|C
Efraím Hernández Xolocotzi|etnobotánica|agricultura tradicional|C
Maximino Martínez|botánica|plantas útiles de México|C
Jerzy Rzedowski|botánica|Vegetación de México|C
Graciela Calderón de Rzedowski|botánica|Flora del Bajío|C
Arturo Gómez-Pompa|ecología tropical|regeneración de selvas|C
Eizi Matuda|botánica|flora de Chiapas|C
María Agustina Batalla Zepeda|botánica|pionera de la botánica mexicana|C
Teófilo Herrera Suárez|micología|flora micológica de México|W
Gastón Guzmán Huerta|micología|hongos alucinógenos del género Psilocybe|C
Evangelina Pérez-Silva|micología|hongos de México|C
María Elena Caso Muñoz|biología marina|equinodermos de México|W
Ramón Riba y Nava Esparza|botánica|helechos de México|C
Carlos Beutelspacher|entomología|mariposas de México|C
Ticul Álvarez Solórzano|mastozoología|mamíferos de México|C
Bernardo Villa Ramírez|mastozoología|murciélagos de México|C
Rodrigo Medellín Legorreta|ecología|conservación de murciélagos|W
Gerardo Ceballos González|ecología|conservación y extinción de especies|C
Exequiel Ezcurra|ecología|ecología de zonas áridas y conservación|W
Julia Carabias Lillo|ecología|conservación y manejo de recursos naturales|C
Rodolfo Dirzo|ecología|interacciones planta-animal y defaunación|C
Daniel Piñero Dalmau|genética de poblaciones|evolución de plantas|C
Valeria Souza Saldívar|ecología microbiana|Cuatro Ciénegas|C
Luis Eguiarte Fruns|evolución|genética de agaves|C
Patricia Moreno-Casasola|ecología|humedales costeros|C
María de los Ángeles Mendoza Ochoa|ecología de poblaciones|demografía vegetal|C
Adolfo Navarro Sigüenza|ornitología|aves de México|C
Enrique Martínez Meyer|ecología|modelación de nichos ecológicos|E
Víctor Manuel Toledo|etnoecología|saberes tradicionales y biodiversidad|C
Jorge Soberón Mainero|ecología|biodiversidad y CONABIO|C
Patricia Koleff Osorio|biodiversidad|CONABIO|C
José Luis Villaseñor|botánica|flora de México|C
Teresa Terrazas Salgado|botánica|anatomía de cactáceas|C
Susana Magallón Puebla|botánica|evolución de las plantas con flor|W
Mario Sousa Sánchez|botánica|leguminosas de México|C
Abisaí García-Mendoza|botánica|agaves de México|C
Leia Scheinvar|botánica|nopales y cactáceas|C
Gonzalo Halffter|entomología y ecología|escarabajos y reservas de la biosfera|C
Enrique Beltrán Castillo|biología y conservación|protozoología y conservación|C
Rafael Navarro González|astrobiología|química prebiótica y Marte|C
Antonio Lazcano Araujo|biología evolutiva|origen de la vida|C
Alicia Negrón Mendoza|química de radiaciones|evolución química|C
George Rosenkranz|química|síntesis de esteroides (Syntex)|C
Francisco Giral|química farmacéutica|productos naturales|C
Alfonso Romo de Vivar|química de productos naturales|sesquiterpenlactonas|C
Lydia Rodríguez Hahn|química orgánica|productos naturales|C
Guillermo Delgado Lamas|química de productos naturales|Instituto de Química, UNAM|E
Raymundo Cea Olivares|química inorgánica|química de elementos representativos|E
Cecilio Álvarez Toledano|química organometálica|Instituto de Química, UNAM|E
Adela Rodríguez Romero|bioquímica estructural|proteínas alergénicas|E
Mariano Martínez Vázquez|química orgánica|productos naturales|E
Leovigildo Quijano|química orgánica|productos naturales|E
Raúl Guillermo Enríquez Habib|química orgánica|resonancia magnética|E
Norah Barba Behrens|química inorgánica|química de coordinación|C
Gabriel Cuevas González-Bravo|química computacional|análisis conformacional|C
José Luis Gázquez Mateos|química física|teoría de funcionales de la densidad y reactividad|E
Alberto Vela Amieva|química teórica|funcionales de la densidad|C
Marcelo Galván Espinosa|química teórica|reactividad química|C
Annik Vivier-Bunge|química teórica|mecanismos de reacción atmosféricos|C
Rubicelia Vargas Fosada|química teórica|estructura electrónica|E
Jorge Garza Olguín|química teórica|métodos de estructura electrónica|C
Tomás Rocha Rinza|química teórica|átomos cuánticos interactuantes (IQA)|C
Fernando Cortés Guzmán|química teórica|teoría cuántica de átomos en moléculas|C
Jesús Hernández Trujillo|química teórica|densidad electrónica y QTAIM|C
Gabriel Merino Hernández|química teórica|aromaticidad y cúmulos|C
Ana María Martínez Vázquez|química teórica|antioxidantes y cúmulos metálicos|C
Carlos Amador Bedolla|química computacional|materiales orgánicos|C
Jaime Keller Torres|química teórica y física|álgebras geométricas|C
Joaquín Tamariz Mascarúa|química orgánica|síntesis orgánica, IPN|C
Francisco Yuste López|química orgánica|síntesis|C
Andoni Garritz Ruiz|educación química|enseñanza de la química|C
José Luis Córdova Frunz|química|química y divulgación|C
Ignacio González Martínez|electroquímica|UAM Iztapalapa|C
Laura Gasque Silva|química inorgánica|química de coordinación|C
Humberto Terrones Maldonado|física|nanoestructuras de carbono|C
Mauricio Terrones Maldonado|ciencia de materiales|nanotubos y grafeno|C
Gerardo Herrera Corral|física de partículas|experimento ALICE del CERN|C
Arnulfo Zepeda Domínguez|física de partículas|Cinvestav|C
Myriam Mondragón Ceballos|física de partículas|simetrías de sabor|C
Miguel Alcubierre Moya|relatividad general|métrica de Alcubierre|C
Darío Núñez Zúñiga|relatividad general|campos escalares|C
Hernando Quevedo Cubillos|relatividad general|geometrotermodinámica|C
Luis Urrutia Ríos|física teórica|teoría cuántica de campos|C
Héctor Morales Técotl|física teórica|gravedad cuántica|C
Alberto Güijosa Hidalgo|física teórica|teoría de cuerdas|C
Matías Moreno Yntriago|física|física de partículas|C
Alejandro Ayala Mercado|física nuclear|plasma de quarks y gluones|C
Arturo Fernández Téllez|física de partículas|BUAP y ALICE|C
Lorenzo Díaz Cruz|física de partículas|física del bosón de Higgs|C
Humberto Salazar Ibargüen|física de rayos cósmicos|observatorios Pierre Auger y HAWC|C
Ana María Cetto Kramis|física|electrodinámica estocástica, OIEA|C
Julieta Fierro Gossman|astronomía|divulgación de la ciencia|C
Antonio Peimbert Torres|astronomía|nebulosas ionizadas|C
Paris Pişmiş|astronomía|primera astrónoma profesional en México|C
Luis Enrique Erro Soler|astronomía|Observatorio de Tonantzintla; IPN|C
Joaquín Gallo Monterrubio|astronomía|Observatorio Astronómico Nacional|C
Deborah Dultzin Kessler|astrofísica|núcleos activos de galaxias|C
Gloria Koenigsberger Horowitz|astronomía|estrellas binarias masivas|C
José Franco López|astrofísica|medio interestelar|C
Vladimir Ávila Reese|cosmología|formación de galaxias|C
Luis Carrasco Bazúa|astronomía|Gran Telescopio Milimétrico|C
Alfonso Serrano Pérez-Grovas|astrofísica|Gran Telescopio Milimétrico|C
Yolanda Gómez Castellanos|radioastronomía|nebulosas planetarias|C
Irene Cruz-González|astrofísica|galaxias activas|C
Rafael Costero Gracia|astronomía|nebulosas planetarias|C
Miriam Peña Cárdenas|astronomía|nebulosas planetarias|C
Marco Arturo Moreno Corral|historia de la astronomía|astronomía mexicana|C
Xavier Hernández Doring|astrofísica|dinámica galáctica|C
William Lee Alardín|astrofísica|estallidos de rayos gamma|C
Joaquín Velázquez de León|astronomía y minería|Real Seminario de Minería, siglo XVIII|C
José Antonio Alzate y Ramírez|ciencias naturales|periodismo científico novohispano|C
Antonio de León y Gama|astronomía|estudio de la Piedra del Sol|C
José Ignacio Bartolache|medicina y matemáticas|Mercurio Volante, primera revista médica de América|C
Carlos de Sigüenza y Góngora|astronomía y matemáticas|Libra astronómica|C
Diego Rodríguez|matemáticas|astronomía en la Nueva España, siglo XVII|C
José Mariano Mociño|botánica|Real Expedición Botánica a Nueva España|C
Martín de la Cruz|medicina|Libellus de medicinalibus Indorum herbis (1552)|C
Andrés Manuel del Río|mineralogía|descubrimiento del vanadio (eritronio)|C
Leopoldo Río de la Loza|química y farmacia|química en el México del siglo XIX|C
Francisco Díaz Covarrubias|astronomía y geodesia|tránsito de Venus de 1874|C
Ángel Anguiano|astronomía|fundador del Observatorio Astronómico Nacional|C
Mariano Bárcena|naturalista|geología y meteorología|C
Antonio del Castillo|geología|Instituto Geológico Nacional|C
José Guadalupe Aguilera|geología|Instituto Geológico de México|C
Ezequiel Ordóñez|geología|exploración petrolera|C
Manuel M. Villada|naturalista|Museo Nacional|C
José Ramírez|botánica|Instituto Médico Nacional|C
Eduardo Liceaga|medicina|salud pública, vacuna antirrábica|C
Rafael Lucio Nájera|medicina|lepra de Lucio|C
Miguel Francisco Jiménez|medicina|absceso hepático amibiano|C
Francisco Montes de Oca|cirugía|cirugía militar|C
Manuel Carmona y Valle|medicina|fiebre amarilla|C
Ángel Gaviño Iglesias|bacteriología|Instituto Bacteriológico Nacional|C
Gustavo Baz Prada|medicina|servicio social en medicina|C
Federico Gómez Santos|pediatría|Hospital Infantil de México; clasificación de la desnutrición|C
Gerardo Varela Mariscal|bacteriología|rickettsias y tifo|C
Manuel Martínez Báez|parasitología|salud pública|C
Miguel E. Bustamante|salud pública|epidemiología|C
Ismael Cosío Villegas|neumología|tuberculosis|C
Aquilino Villanueva|urología|salud pública|C
Mario Salazar Mallén|inmunología|alergia|C
José Joaquín Izquierdo|fisiología|historia de la medicina|C
Efrén C. del Pozo|fisiología|farmacología|C
Silvestre Frenk Freund|pediatría|nutrición infantil|C
Alfonso Escobar Izquierdo|neuropatología|Instituto de Investigaciones Biomédicas|C
Ramón de la Fuente Muñiz|psiquiatría|Instituto Nacional de Psiquiatría|C
Clemente Robles Castillo|neurocirugía|pionero de la neurocirugía|C
Manuel Velasco Suárez|neurocirugía|Instituto Nacional de Neurología|C
Raúl Hernández Peón|neurofisiología|atención y sueño|C
Ricardo Miledi|neurofisiología|transmisión sináptica|C
Feggy Ostrosky Shejet|neuropsicología|evaluación neuropsicológica|C
Roberto Prado Alcalá|neurobiología|memoria|C
Marcia Hiriart Urdanivia|fisiología|células beta del páncreas|C
Ana María López Colomé|neuroquímica|retina|C
Donato Alarcón Segovia|reumatología|lupus eritematoso|C
Jaime Sepúlveda Amor|salud pública|vacunación y VIH|C
Julio Frenk Mora|salud pública|sistemas de salud|C
Jesús Kumate Rodríguez|infectología|salud pública y vacunación|C
José Laguna García|bioquímica|enseñanza de la bioquímica|C
Antonio Velázquez Arellano|genética humana|errores innatos del metabolismo|C
Salvador Armendares Sagrera|genética|genética humana|C
Fabio Salamanca Gómez|genética médica|IMSS|C
Teresa Corona Vázquez|neurología|enfermedades desmielinizantes|C
Edmundo Calva Mercado|biología molecular|Salmonella|C
Carlos Larralde Rangel|inmunología|cisticercosis|C
Librado Ortiz Ortiz|inmunología|amibiasis|C
Yolanda López Vidal|microbiología|Helicobacter pylori|C
Esther Orozco Orozco|parasitología molecular|Entamoeba histolytica|C
Isaura Meza Gómez Palacio|biología celular|amibas y citoesqueleto|C
Patricia Talamás Rohana|biología celular|parásitos|C
Celia Alpuche Aranda|infectología|resistencia antimicrobiana|E
Janine Ramsey Willoquet|ecología de vectores|enfermedad de Chagas|E
Mario Henry Rodríguez López|epidemiología|paludismo|E
Lizbeth López Carrillo|epidemiología|cáncer y ambiente|E
María Lourdes García García|epidemiología|tuberculosis|E
Alejandro Mohar Betancourt|oncología|epidemiología del cáncer|C
Samuel Ponce de León Rosales|infectología|epidemiología hospitalaria|C
Jaime Mas Oliva|bioquímica|lipoproteínas|C
Carlos Viesca Treviño|historia de la medicina|medicina prehispánica|C
Xavier Soberón Mainero|biotecnología|ingeniería de proteínas|C
Alejandra Bravo de la Parra|biotecnología|toxinas insecticidas de Bacillus thuringiensis|C
Mario Soberón Chávez|biotecnología|toxinas Cry|C
Susana López Charretón|virología|rotavirus|C
Octavio Tonatiuh Ramírez Reivich|bioingeniería|cultivo de células|C
Gabriela Olmedo Álvarez|genética microbiana|Cinvestav|C
Beatriz Xoconostle Cázares|biotecnología vegetal|Cinvestav|C
Alejandra Covarrubias Robles|biología molecular de plantas|tolerancia a sequía|C
Ana Paulina Barba de la Rosa|bioquímica|proteínas del amaranto|C
Marietta Tuena Sangri|bioquímica|bioenergética|C
Diego González Halphen|bioquímica|complejos mitocondriales|C
Antonio Peña Díaz|bioquímica|transporte en levaduras|W
Hugo Barrera Saldaña|biología molecular|genética humana y biotecnología|W
Rosaura Ruiz Gutiérrez|biología|historia y enseñanza de la biología|W
Juan Luis Cifuentes Lemus|biología marina|divulgación|C
Elva Escobar Briones|oceanografía|ecología del mar profundo|C
Takeo Ángel Kato Yamakake|genética|razas de maíz|C
Edmundo Taboada Ramírez|fitomejoramiento|maíz|C
Arturo Argueta Villamar|etnobiología|saberes indígenas|C
Servando de la Cruz-Reyna|vulcanología|Popocatépetl|C
Hugo Delgado Granados|vulcanología|glaciares y volcanes|C
José Lugo Hubp|geomorfología|relieve de México|C
Fernando Ortega Gutiérrez|geología|petrología metamórfica|C
Susana Alaniz Álvarez|geología|geología estructural|C
Ana Lillian Martín del Pozzo|vulcanología|peligro volcánico|C
Luisa Tan Molina|química atmosférica|calidad del aire|C
Telma Castro Romero|física atmosférica|aerosoles|C
Carlos Gay García|ciencias atmosféricas|cambio climático|C
Víctor Magaña Rueda|climatología|variabilidad climática|C
Ernesto Jáuregui Ostos|climatología|clima urbano|C
Renato Iturriaga Acevedo|computación|pionero de la computación en México|C
Enrique Calderón Alzati|computación|primeras redes y software|C
Christian Lemaître León|inteligencia artificial|sistemas multiagente|C
Sergio Rajsbaum Gorodezky|computación|cómputo distribuido|C
Edgar Sánchez-Sinencio|ingeniería electrónica|circuitos integrados analógicos|C
Víctor Celorio|ingeniería|impresión de libros bajo demanda|C
Manuel Mondragón|ingeniería militar|fusil Mondragón|C
Heberto Castillo Martínez|ingeniería|estructura tridilosa|C
Javier Barros Sierra|ingeniería civil|rector de la UNAM|C
Fernando Hiriart Balderrama|ingeniería|hidroelectricidad|C
Sergio Alcocer Martínez de Castro|ingeniería estructural|ingeniería sísmica|C
José Luis Fernández Zayas|ingeniería térmica|energía solar|C
Gerardo Suárez Reynoso|sismología|riesgo sísmico|C
Sotero Prieto Rodríguez|matemáticas|fundador de la matemática moderna en México|C
Alfonso Nápoles Gándara|matemáticas|Instituto de Matemáticas, UNAM|C
Alberto Barajas Celis|matemáticas|gravitación|C
Roberto Vázquez García|matemáticas|topología|C
Francisco Zubieta Russi|matemáticas|lógica y Sociedad Matemática Mexicana|C
Emilio Lluis Riera|matemáticas|álgebra|C
Guillermo Torres Díaz|matemáticas|topología|C
Humberto Cárdenas Trigos|matemáticas|álgebra|C
Félix Recillas Juárez|matemáticas|geometría algebraica|C
Santiago López de Medrano|matemáticas|sistemas dinámicos|C
Xavier Gómez-Mont Ávalos|matemáticas|geometría compleja|C
Ernesto Lacomba Zamora|matemáticas|mecánica celeste|C
Raymundo Bautista Ramos|matemáticas|teoría de representaciones|C
Luis Montejano Peimbert|matemáticas|geometría convexa|C
Laura Ortiz Bobadilla|matemáticas|ecuaciones diferenciales complejas|C
Ana Meda Guardiola|matemáticas|probabilidad y divulgación|C
Isabel Hubard Escalera|matemáticas|politopos abstractos|C
Gabriela Araujo Pardo|matemáticas|combinatoria y gráficas|C
María de la Paz Álvarez Scherer|matemáticas|historia y enseñanza de la matemática|C
Graciela Salicrup|matemáticas|topología categórica|C
Adolfo Sánchez Valenzuela|matemáticas|supergeometría|C
Carlos Prieto de Castro|matemáticas|topología algebraica|C
Víctor Neumann-Lara|matemáticas|teoría de gráficas|C
Jorge Urrutia Galicia|matemáticas|geometría computacional|C
Javier Bracho Carpizo|matemáticas|geometría|C
Guillermo Grabinsky Steider|matemáticas|análisis|C
Pablo Padilla Longoria|matemáticas aplicadas|biomatemáticas|C
Jorge Ize Lamache|matemáticas|análisis no lineal|C
Hortensia Galeana Sánchez|matemáticas|teoría de gráficas|C
Lourdes Esteva Peralta|matemáticas|modelos epidemiológicos|C
Faustino Sánchez Garduño|matemáticas|biomatemáticas|C
Begoña Fernández Fernández|matemáticas|probabilidad|C
Luis Gorostiza Ortega|matemáticas|procesos estocásticos|C
Víctor Pérez-Abreu Carrión|estadística|probabilidad y estadística|C
José Seade Kuri|matemáticas|singularidades|C
Ricardo Berlanga Zubiaga|matemáticas|geometría|C
Fernando Brambila Paz|matemáticas aplicadas|modelación|C
Gilberto Calvillo Vives|matemáticas|estadística nacional|C
Rafael Barrio Paredes|física|sistemas complejos|C
Germinal Cocho Gil|física|sistemas complejos|C
Octavio Miramontes Vidal|física|sistemas complejos|C
José Luis Mateos Trigos|física|dinámica no lineal|C
Eugenio Ley Koo|física|física atómica y molecular|C
Rosalío Rodríguez Zepeda|física|física estadística|C
Gerardo García Naumis|física|materia condensada|C
Ignacio Garzón Sosa|física|cúmulos atómicos|C
Rocío Jáuregui Renaud|física|óptica cuántica|C
Víctor Romero Rochín|física|gases cuánticos|C
Luis Mochán Backal|física|óptica de superficies|C
Juan Manuel Lozano Mejía|física|física teórica|C
Marcos Rosenbaum Pitluck|física|física matemática|C
Ángel Dacal Alonso|física nuclear|física nuclear|C
Juan de Oyarzábal Orueta|física|Instituto de Física, UNAM|C
Alfonso Mondragón Ballesteros|física|física nuclear teórica|C
Héctor Riveros Rotgé|física|enseñanza de la física|C
Jorge Rickards Campbell|física|aceleradores de partículas|C
Luis Estrada Martínez|física|divulgación de la ciencia|C
Jorge Barojas Weber|física|enseñanza de la física|C
Rafael Pérez Pascual|física|física y divulgación|C
Alicia Oliver Gutiérrez|física|nanopartículas en sólidos|C
María Esther Ortiz Salazar|física|física nuclear|C
Vivianne Marquina Fábrega|física|física del estado sólido|C
María Ester Brandan Siqués|física médica|dosimetría|C
Patricia Goldstein Menache|física|física estadística|C
Silvia Bulbulian Garabedian|química nuclear|Instituto Nacional de Investigaciones Nucleares|C
Rosa María Velasco Belmont|física|física estadística|E
Julia Tagüeña Parga|física|física del estado sólido y divulgación|E
Carmen Varea Gilabert|física|física teórica|E
Federico Méndez Lavielle|física|física de fluidos|E
Juan Carlos Alonso Huitrón|física|física del estado sólido|E
Marcelino Barboza Flores|física|física del estado sólido|E
Gregorio Hernández Cocoletzi|física|física y su historia|E
Fray de Landa Castillo Alvarado|física|física del estado sólido|E
Juan Manuel Espíndola Castro|geofísica|vulcanología|E
Violeta Múgica Álvarez|química ambiental|contaminación atmosférica|E
Alberto Rojas Hernández|química física|química analítica|E
Luis Verde Star|matemáticas|análisis|E
Roberto Quezada Batalla|matemáticas|análisis funcional|E
Juan Faustino Aguilera Granja|física|física de materiales|E
Alejandro Pares Sierra|oceanografía física|CICESE|E
Arturo Ruiz Luna|manejo costero|CIAD|E
Andrés Sandoval Espinosa|física|física nuclear|E
Pedro Bosch Giral|química|catalizadores|E
José Francisco Delgado Reyes|química|IPN|E
Guadalupe Palacios Vargas|entomología|biología de insectos|E
Claudio Delgadillo Moya|botánica|musgos de México|E
Jorge Llorente Bousquets|biología evolutiva|biogeografía de mariposas|E
Zacarías Malacara Hernández|óptica|diseño óptico|C
Alejandro Cornejo Rodríguez|óptica|metrología óptica|C
Fernando Mendoza Santoyo|óptica|interferometría|C
Eugenio Méndez Méndez|óptica|óptica de superficies rugosas|C
José Manuel Saniger Blesa|ciencia de materiales|instrumentación|C
Eduardo Matos Moctezuma|arqueología|excavación del Templo Mayor|C
Linda Manzanilla Naim|arqueología|Teotihuacan|C
Juan Comas Camps|antropología física|antropología física en México|C
Santiago Genovés Tarazaga|antropología física|experimento Acali|C
Pablo Martínez del Río|prehistoria|poblamiento de América|C
Manuel Gamio Martínez|antropología|antropología mexicana moderna|C
Ángel Palerm Vich|antropología|sistemas hidráulicos mesoamericanos|C
Alfredo López Austin|historia y antropología|cosmovisión mesoamericana|C
Julieta Ramos-Elorduy|entomología|insectos comestibles|C
Lourdes Arizpe Schlosser|antropología|desarrollo y cultura|C
Guillermo Bonfil Batalla|antropología|México profundo|C
Elí de Gortari|filosofía de la ciencia|lógica dialéctica|C
Elías Trabulse|historia de la ciencia|ciencia en la Nueva España|C
Ignacio Bernal|arqueología|Museo Nacional de Antropología|C
Alfonso Caso Andrade|arqueología|Monte Albán|C
Jorge A. Vivó Escoto|geografía|geografía de México|C
Ana Barahona Echeverría|historia de la biología|genética e historia|C
Carlos López Beltrán|historia de la ciencia|herencia biológica|C
Juan Pedro Laclette San Román|inmunología|cisticercosis|C
Rodolfo Quintero Ramírez|biotecnología|ingeniería de bioprocesos|C
Ramón Peralta-Fabi|física|física de fluidos y sistemas complejos|C
Ana Flisser Steinbruch|parasitología|Taenia solium|C
Kaethe Willms Manning|parasitología|cisticercos|C
Raúl Mancilla Jiménez|patología|tuberculosis|C
Ignacio Chávez Rivera|cardiología|Instituto Nacional de Cardiología|C
Fause Attie Cury|cardiología|cardiopatías congénitas|C
Jaime Litvak King|arqueología|arqueología computacional|C
Francisco Javier Clavijero|historia natural|Historia antigua de México, siglo XVIII|C
Gabriela Frías Villegas|ingeniería aeroespacial|misiones de la NASA|C
José Hernández Moreno|ingeniería|astronauta, mamografía digital|C
Katya Echazarreta|ingeniería eléctrica|primera mujer nacida en México en el espacio|C
Pablo Kuri Morales|epidemiología|vigilancia epidemiológica|C
Liliana Quintanar Vera|química bioinorgánica|metales en enfermedades neurodegenerativas|C
Fausto de Elhuyar|química y metalurgia|codescubridor del wolframio (1783); director del Real Seminario de Minería de la Nueva España|C
Luis Rivera Terrazas|física y astronomía|fundador de la Escuela de Ciencias Físico-Matemáticas y rector de la Universidad Autónoma de Puebla|C
Paris Pişmiş|astronomía|cúmulos estelares y nebulosas (catálogo Pişmiş); pionera de la astronomía en Tonantzintla y la UNAM|C
Efrén C. del Pozo|fisiología y farmacología|investigación fisiológica y organización universitaria en la UNAM|C
Eli de Gortari|filosofía de la ciencia|lógica y metodología de la ciencia en México|C
Enriqueta García Amaro|climatología|adaptación de la clasificación climática de Köppen a la República Mexicana|C
Matilde Montoya|medicina|primera mujer titulada como médica en México (1887)|C
"""

def scientists():
    """List of dicts {name, field, note, source} (source: P, E, W or C; see the module docstring)."""
    out, seen = [], set()
    for line in _DATA.strip().splitlines():
        name, field, note, src = (x.strip() for x in line.split("|"))
        if name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "field": field, "note": note, "source": src})
    return out
