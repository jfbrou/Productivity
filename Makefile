.PHONY: paper note

paper:
	cd paper && latexmk

note:
	cd paper && latexmk note.tex
