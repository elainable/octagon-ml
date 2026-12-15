CC = gcc
# reassociation lets the sums over cells run four at a time; NaN checks still work
CFLAGS = -O3 -march=native -fno-math-errno -fassociative-math -fno-signed-zeros -fno-trapping-math -pthread

build/octagon: src/*.elc
	mkdir -p build
	elcc -g src/octagon_main.elc build/octagon.c
	$(CC) $(CFLAGS) build/octagon.c -o $@ -lm -lmvec $(shell pkg-config --cflags --libs raylib)

clean:
	rm -rf build
