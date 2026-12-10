# Shoe Generator – Edges2Shoes

## Opis projekta

Cilj projekta je generiranje realističnih fotografija cipela iz ulaznih slika njihovih kontura (skica) primjenom generativnih modela dubokog učenja. Model treba zadržati oblik i strukturu ulazne skice te generirati uvjerljive boje, teksture i detalje cipele.

Projekt se temelji na pristupu *image-to-image translation*, pri kojem se slika iz jedne domene (konture) prevodi u sliku druge domene (fotografije). Primarni pristup je uvjetovani difuzijski model, dok je pix2pix, temeljen na uvjetovanoj generativnoj suparničkoj mreži (cGAN), predviđen kao alternativni pristup u slučaju ograničenih računalnih resursa.

## Skup podataka

Koristi se skup podataka [Edges2Shoes](https://www.kaggle.com/datasets/balraj98/edges2shoes-dataset), koji sadrži približno 50 000 primjera fotografija cipela i pripadajućih prikaza rubova.

Svaki primjer sastoji se od ulazne slike kontura i referentne fotografije cipele. Podaci će se pripremiti za treniranje, validaciju i testiranje modela, uz međusobno odvojene skupove i usklađene prostorne transformacije ulaznih i referentnih slika.