COCO  := data/coco
COCO_URL := http://images.cocodataset.org

.PHONY: coco
coco: \
	$(COCO)/val2017.json \
	$(COCO)/images/val2017 \
	$(COCO)/train2017.json \
	$(COCO)/images/train2017

$(COCO)/%.json: $(COCO)/annotations/instances_%.json $(COCO)/images/%
	python bench/repack-coco.py $< $@ $*

$(COCO)/images/%:
	curl -fL --create-dirs -o $(COCO)/$*.zip $(COCO_URL)/zips/$*.zip
	unzip -q $(COCO)/$*.zip -d $(COCO)/images
	rm $(COCO)/$*.zip

$(COCO)/annotations/instances_%.json:
	curl -fL --create-dirs -o $(COCO)/annotations.zip $(COCO_URL)/annotations/annotations_trainval2017.zip
	unzip -qo $(COCO)/annotations.zip -d $(COCO)
	rm $(COCO)/annotations.zip
	touch $@
