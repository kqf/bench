COCO  := data/coco
SPLIT ?= val2017
COCO_URL := http://images.cocodataset.org

.PHONY: coco
coco: $(COCO)/$(SPLIT).json $(COCO)/images/$(SPLIT)

$(COCO)/$(SPLIT).json: $(COCO)/annotations/instances_$(SPLIT).json
	python bench/repack-coco.py $< $@ $(SPLIT)

$(COCO)/images/$(SPLIT):
	curl -fL --create-dirs -o $(COCO)/$(SPLIT).zip $(COCO_URL)/zips/$(SPLIT).zip
	unzip -q $(COCO)/$(SPLIT).zip -d $(COCO)/images
	rm $(COCO)/$(SPLIT).zip

$(COCO)/annotations/instances_$(SPLIT).json:
	curl -fL --create-dirs -o $(COCO)/annotations.zip $(COCO_URL)/annotations/annotations_trainval2017.zip
	unzip -qo $(COCO)/annotations.zip -d $(COCO)
	rm $(COCO)/annotations.zip
	touch $@
